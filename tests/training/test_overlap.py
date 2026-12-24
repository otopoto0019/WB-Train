from concurrent.futures import ThreadPoolExecutor
import copy
import os
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

import torch

import wb.training.cuda.transfer as compact_rows
import wb.rollout.collector as cpu_rollout
from wb.training import trainer, batch, pipeline, loss as losses
from wb.models.value import PolicyWithBaseline


def sample():
    rng = torch.Generator().manual_seed(123)
    rows = []
    for game, seat, size in [(0, 0, 3), (1, 1, 2), (0, 1, 4), (1, 0, 2)]:
        context = torch.randn(4, generator=rng).numpy()
        moves = torch.randn(size, 3, generator=rng).numpy()
        rows.append((compact_rows.CompactRow(context, moves), game, seat, size-1))
    return rows, [(1, -1), (-1, 1)]


class Overlap(TestCase):
    def test_single_worker_jobs(self):
        args = SimpleNamespace(workers=1, rollout_jobs=0, device="cuda")
        with mock.patch.dict(os.environ, WB_OVERLAP="1"):
            self.assertEqual(cpu_rollout.job_count(args, 4), 2)
            self.assertEqual(cpu_rollout.job_count(args, 1), 1)
        with mock.patch.dict(os.environ, WB_OVERLAP="0"):
            self.assertEqual(cpu_rollout.job_count(args, 4), 1)

    def test_gradient_and_entropy(self):
        rows, rewards = sample()
        for coef in (0, 0.03):
            with self.subTest(coef=coef), ThreadPoolExecutor(1) as executor:
                model = PolicyWithBaseline(7, 4)
                ref = copy.deepcopy(model)
                entropy, expected = torch.zeros(()), torch.zeros(())
                n, _ = batch._backward_chunk(ref, torch.device("cpu"), rows, rewards, 2,
                                            coef > 0, coef, expected)
                pipe = pipeline._BatchBackward(executor, None, model, 2, 8, 5, coef, entropy)
                with torch.no_grad():
                    pipe.consume(rows[:2], [])
                    self.assertFalse(pipe.tasks)
                    pipe.consume(rows[2:3], [(0, rewards[0])])
                    pipe.consume(rows[3:], [(1, rewards[1])])
                self.assertEqual(pipe.finish(), (n, 4))
                self.assertEqual(pipe.early_games, 1)
                torch.testing.assert_close(entropy, expected)
                for x, y in zip(model.parameters(), ref.parameters()):
                    torch.testing.assert_close(x.grad, y.grad, rtol=1e-5, atol=1e-6)

    def test_missing_game_and_background_error(self):
        rows, rewards = sample()
        with ThreadPoolExecutor(1) as executor:
            pipe = pipeline._BatchBackward(executor, None, PolicyWithBaseline(7, 4),
                                      2, 1, 0, 0, torch.zeros(()))
            pipe.consume([], [(0, rewards[0])])
            with self.assertRaisesRegex(RuntimeError, "終局"):
                pipe.finish()
            with mock.patch.object(batch, "_backward_chunk", side_effect=ValueError("backward")):
                pipe.consume(rows[1:2], [(1, rewards[1])])
                with self.assertRaisesRegex(ValueError, "backward"):
                    pipe.finish()

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_backward_before_last_game_and_single_update(self):
        args = SimpleNamespace(games=2, batch_size=2, train_chunk=8, entropy_coef=0.01,
                               target_entropy=None, entropy_lr=0, entropy_min=0, entropy_max=1,
                               policy_clip=10, value_clip=50)
        model = PolicyWithBaseline(7, 4).cuda()
        ref = copy.deepcopy(model)
        rows, rewards = sample()
        started = Event()
        caller = torch.cuda.current_stream()
        original = batch._backward_chunk

        def backward(*args):
            self.assertNotEqual(caller, torch.cuda.current_stream())
            result = original(*args)
            torch.cuda.current_stream().synchronize()
            started.set()
            return result

        def rollout(*args, pipeline):
            if pipeline is None:
                return rows, rewards
            pipeline.consume(rows[:3], [(0, rewards[0])])
            # The second result is unavailable until real CUDA backward finishes.
            self.assertTrue(started.wait(timeout=15))
            for p, q in zip(model.parameters(), ref.parameters()):
                self.assertTrue(torch.equal(p, q))
            pipeline.consume(rows[3:], [(1, rewards[1])])
            return [], rewards

        def run(net, mode):
            opt = torch.optim.SGD(net.parameters(), lr=0.1)
            with mock.patch.dict(os.environ, WB_OVERLAP=mode, WB_VRAM_EVERY="0", WB_SAVE_GAMES="0"), \
                    mock.patch.object(opt, "step", wraps=opt.step) as update:
                trainer._train(args, net, opt, None, None, None, [True], rollout=rollout)
                update.assert_called_once()

        with mock.patch.object(batch, "_backward_chunk", side_effect=backward):
            run(model, "1")
        run(ref, "0")
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)

class TransferTests(TestCase):
    def test_packed_targets(self):
        for n in (1, 4):
            rows = [r[0] for r in sample()[0][:n]]
            sizes = list(map(len, rows))
            end = 4*n + 3*sum(sizes)
            host = torch.empty(end + end % 2 + 5*n)
            targets = sizes, [2**25+1]*n, [-0.5]*n
            self.assertEqual(compact_rows.pack_training(host, 4*n, 3, rows, targets), end)
            for actual, expected in zip(compact_rows.unpack_targets(host, end, n), targets):
                torch.testing.assert_close(actual, torch.tensor(expected))

    def test_slot_lifetime(self):
        pool = compact_rows.StagingPool()
        empty = torch.empty
        with mock.patch("torch.cuda.Event", side_effect=mock.Mock), mock.patch(
                "torch.empty", side_effect=lambda n, **kw: empty(n)) as allocate:
            first, event = pool.acquire(100)
            second, done = pool.acquire(100)
            event.query.return_value = False
            done.query.return_value = True
            self.assertNotEqual(pool.acquire(100)[0].data_ptr(), first.data_ptr())
            self.assertEqual(pool.acquire(90)[0].data_ptr(), second.data_ptr())
            pool.acquire(70000)
            self.assertEqual(allocate.call_count, 4)

    def test_transfer_dependencies(self):
        host, copy, compute, event = [mock.Mock() for _ in range(4)]
        with mock.patch("torch.cuda.current_stream", return_value=compute), \
                mock.patch("torch.cuda.stream"):
            batch = compact_rows.transfer(host, "cuda", event, copy)
        host.to.assert_called_once_with("cuda", non_blocking=True)
        event.record.assert_called_once_with(copy)
        compute.wait_event.assert_called_once_with(event)
        batch.record_stream.assert_called_once_with(compute)
        event.synchronize.assert_not_called()

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_copy_reuse(self):
        rows = [d[0] for d in sample()[0]]
        results = []
        for i in range(64):
            targets = list(map(len, rows)), [i]*4, [-i]*4
            results.append(compact_rows.tensors(rows, "cuda", targets=targets))
        for i, (c, m, sizes, choices, rewards) in enumerate(results):
            self.assertEqual(choices.tolist(), [i]*4)
            self.assertEqual(rewards.tolist(), [-i]*4)
            self.assertEqual(sizes.tolist(), [3, 2, 4, 2])

class FlatLossTests(TestCase):
    def test_analytic_gradient(self):
        scores = torch.tensor([1., 2., 2., -700., 111., 112.], requires_grad=True)
        sizes = [1, 3, 2]
        choices = torch.tensor([0, 2, 0])
        adv = torch.tensor([-1., 0.5, 1.])
        meta = losses.group_metadata(scores, sizes)
        for coef in (0., .03):
            logp, _, norm = losses.flat_log_probs_and_entropy(scores, sizes, choices, meta)
            ref = -(logp * adv).sum() - coef * norm.sum()
            loss, total = losses.FlatPolicyLoss.apply(scores, *meta, choices, adv, coef)
            torch.testing.assert_close(ref, loss)
            if coef:
                torch.testing.assert_close(norm.sum(), total)
            for_grad = lambda x: torch.autograd.grad(x/32, scores)[0]
            torch.testing.assert_close(for_grad(ref), for_grad(loss))

class PrefetchTests(TestCase):
    def test_background_packing(self):
        import threading
        records, rewards = sample()
        caller = threading.get_ident()
        threads = []
        original = compact_rows.prepare

        def pack(*args):
            threads.append(threading.get_ident())
            return original(*args, pin=False)

        with ThreadPoolExecutor(1) as prep, ThreadPoolExecutor(1) as backward, \
                mock.patch.object(compact_rows, "prepare", side_effect=pack):
            model = PolicyWithBaseline(7, 4)
            pipe = pipeline._BatchBackward(backward, None, model, 2, 4, 0, .01, torch.zeros(()), prep)
            pipe.consume(records.copy(), list(enumerate(rewards)))
            self.assertEqual(pipe.finish(), (4, 11))
            self.assertTrue(threads and caller not in threads)
        with mock.patch.object(compact_rows, "prepare", side_effect=pack):
            host, _, n, _, _, _, _, end = batch._prepare_flat(records, rewards)
        sizes, actions, values = compact_rows.unpack_targets(host, end, n)
        self.assertEqual(sizes.tolist(), [3, 2, 4, 2])
        self.assertEqual(actions.tolist(), [2, 1, 3, 1])
        self.assertEqual(values.tolist(), [1, 1, -1, -1])

class SparseTransferTests(TestCase):
    def test_payload(self):
        for end in (30, 31):
            for targets in (False, True):
                for count in (0, 4, end):
                    n = 3
                    host = torch.zeros(end + (end%2 + 5*n if targets else 0))
                    if count:
                        host[:count] = torch.arange(count)
                        host[0] = -0.
                    if targets:
                        host[end+end%2:] = torch.arange(5*n)
                    ref = host.clone()
                    sent = compact_rows.compact_payload(host, end, targets)
                    dense, tail = compact_rows.restore_features(sent, end, n, targets)
                    self.assertTrue(torch.equal(dense.view(torch.int32), ref[:end].view(torch.int32)))
                    if targets:
                        for a, b in zip(compact_rows.unpack_targets(sent, tail, n),
                                        compact_rows.unpack_targets(ref, end, n)):
                            self.assertTrue(torch.equal(a, b))

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_prefetched_payload(self):
        rows, rewards = sample()
        for row, *_ in rows:
            row.context[:] = 0
            row.moves[:, 1:] = 0
        with mock.patch.dict(os.environ, WB_SPARSE_TRANSFER="1"), ThreadPoolExecutor(1) as prep:
            host_data = prep.submit(batch._prepare_flat, rows, rewards).result()
            features = [r[0] for r in rows]
            c, m, lengths, choices, values = compact_rows.tensors(
                features, "cuda", targets=([3,2,4,2], [2,1,3,1], [1,1,-1,-1]), prepared=host_data)
            rc, rm = compact_rows.tensors(features, "cpu")
            torch.testing.assert_close(c.cpu(), rc)
            torch.testing.assert_close(m.cpu(), rm)
            self.assertEqual(lengths.tolist(), [3,2,4,2])
            self.assertEqual(choices.tolist(), [2,1,3,1])
            self.assertEqual(values.tolist(), [1,1,-1,-1])
