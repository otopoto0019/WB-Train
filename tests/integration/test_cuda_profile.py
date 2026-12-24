from unittest import TestCase, skipUnless
import torch
from wb.monitoring.cuda_profile import Capture, summarize


class ProfileTests(TestCase):
    def test_concurrent_streams(self):
        def span(name, cat, ts, dur, device=0):
            return dict(name=name, cat=cat, ph="X", ts=ts, dur=dur, args=dict(device=device))
        events = [span("WB measured updates", "user_annotation", 1000, 10000),
                  span("linear", "kernel", 2000, 3000),
                  span("relu", "kernel", 4000, 2000),
                  span("Memcpy HtoD", "gpu_memcpy", 500, 2500),
                  span("Memcpy DtoH", "gpu_memcpy", 9000, 3000),
                  span("cudaStreamSynchronize", "cuda_runtime", 7000, 3000),
                  span("other", "kernel", 1000, 10000, 1)]
        data = summarize(events, 2, 0)
        self.assertEqual(data["games_s"], 200)
        self.assertEqual(data["busy_ms"], 7)
        self.assertEqual(data["gap_ms"], 3)
        self.assertEqual(data["kernel_ms"], 4)
        self.assertEqual(data["h2d_ms"], 2)
        self.assertEqual(data["d2h_ms"], 2)
        self.assertEqual(data["host_sync_ms"], 3)
        with self.assertRaisesRegex(RuntimeError, "CUPTI"):
            summarize(events[:1], 2, 0)

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_capture(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as directory:
            c = Capture(torch.device("cuda"), Path(directory)/"policy.pt", 0, 1, 1)
            c.begin(0)
            try:
                x = torch.randn(512,512).cuda()
                (x @ x).cpu()
                c.finish(0, 1)
                self.assertTrue((c.directory / "summary.json").is_file())
            finally:
                c.close()
