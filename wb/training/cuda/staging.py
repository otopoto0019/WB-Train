import torch


class StagingPool:
    """Two growable host slots per training thread. Never overwrite an active DMA."""
    def __init__(self):
        self.slots = [None, None]
        self.index = 0

    def acquire(self, size):
        index = self.index
        self.index ^= 1
        slot = self.slots[index]
        if slot is None or slot[0].numel() < size or not slot[1].query():
            # PyTorch's pinned allocator defers reuse of discarded in-flight
            # storage. Round capacities to amortize varying candidate counts.
            capacity = (size + 65535) // 65536 * 65536
            slot = (torch.empty(capacity, dtype=torch.float32, pin_memory=True),
                    torch.cuda.Event())
            self.slots[index] = slot
        return slot[0][:size], slot[1]


def transfer(host, device, copied, stream):
    compute = torch.cuda.current_stream(device)
    if stream is None:
        batch = host.to(device, non_blocking=True)
        copied.record(compute)
    else:
        # The next chunk can transfer while the previous backward runs.
        with torch.cuda.stream(stream):
            batch = host.to(device, non_blocking=True)
            copied.record(stream)
        compute.wait_event(copied)
        batch.record_stream(compute)
    return batch
