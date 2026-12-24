"""Asynchronous batches. Only the backward thread writes gradients."""
import os
from threading import BoundedSemaphore

import torch

from wb.rollout.replay import CompactRow
from wb.training import batch


class _BatchBackward:
    """One writer for gradients. Only complete games cross the thread boundary."""

    def __init__(self, executor, cuda_stream, model, count, limit, max_rows, coef, entropy_sum, prep=None):
        self.prep = prep
        self.slots = BoundedSemaphore(2)
        self.executor = executor
        self.stream = cuda_stream
        self.model = model
        self.count = count
        self.limit = limit
        self.max_rows = max_rows
        self.coef = coef
        self.entropy_sum = entropy_sum
        self.games = {i: [] for i in range(count)}
        self.tasks = []
        self.early_games = 0
        if self.stream is not None:
            # The preceding optimizer step and this batch's zero scalar must be visible.
            self.stream.wait_stream(torch.cuda.current_stream(entropy_sum.device))

    def consume(self, history, ended):
        """Move this round's learner decisions into per-game buffers."""
        for decision in history:
            self.games[decision[1]].append(decision)
        history.clear()
        ready, rewards = [], {}
        for index, reward in ended:
            decisions = self.games.pop(index)
            if not decisions:
                continue
            ready.extend(decisions)
            rewards[index] = reward
        if not ready:
            return
        if self.games:
            self.early_games += len(rewards)
        if (self.prep is None or not isinstance(ready[0][0], CompactRow)
                or getattr(self.model, "hierarchical", False) or os.getenv("WB_SHARE_FUSION") == "1"):
            self.tasks.append(self.executor.submit(self._backward, ready, rewards))
            return
        for chunk in batch._chunks(ready, self.limit, self.max_rows):
            # Never block rollout collection or queue unbounded pinned storage.
            if self.slots.acquire(blocking=False):
                pending = self.prep.submit(batch._prepare_flat, chunk, rewards)
                self.tasks.append(self.executor.submit(self._consume_prepared, chunk, rewards, pending))
            else:
                self.tasks.append(self.executor.submit(self._backward, chunk, rewards))

    @torch.enable_grad()
    def _consume_prepared(self, chunk, rewards, pending):
        try:
            with torch.cuda.stream(self.stream):
                return batch._backward_chunk(self.model, self.entropy_sum.device, chunk, rewards,
                                       self.count, self.coef > 0, self.coef, self.entropy_sum,
                                       pending.result())
        finally:
            self.slots.release()

    @torch.enable_grad()
    def _backward(self, ready, rewards):
        entropy_count = peak_rows = 0
        with torch.cuda.stream(self.stream):
            for chunk in batch._chunks(ready, self.limit, self.max_rows):
                n, rows = batch._backward_chunk(
                    self.model, self.entropy_sum.device, chunk, rewards, self.count,
                    self.coef > 0, self.coef, self.entropy_sum,
                )
                entropy_count += n
                peak_rows = max(peak_rows, rows)
        return entropy_count, peak_rows

    def finish(self):
        if self.games:
            raise RuntimeError("終局していない対局があります")
        results = [task.result() for task in self.tasks]
        if self.stream is not None:
            # Clip and update on the caller stream. Keep side-stream gradient
            # storage alive until that stream is finished using it.
            caller = torch.cuda.current_stream(self.entropy_sum.device)
            caller.wait_stream(self.stream)
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.record_stream(caller)
        return sum(n for n, _ in results), max((rows for _, rows in results), default=0)
