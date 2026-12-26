import unittest
import torch
import numpy as np
from wb.rollout.replay import CompactRow
from wb.models.fusion import CompactDistribution, rank, unrank, select
from wb.features.h2.fusion import expand
from wb.models.policy import EmbeddingPolicy
from wb.models.projection import _project


class CompactTest(unittest.TestCase):
    def test_ranks(self):
        for n in range(1, 9):
            for i in range(2**n-1):
                self.assertEqual(rank(n, unrank(n, i)), i)

    def test_joint(self):
        torch.manual_seed(7)
        model = EmbeddingPolicy(1288)
        model.hierarchical = True
        rows = []
        for layout in [(8,), (1, 3), (), (2, 2)]:
            m = np.zeros((sum(layout)+3,148),np.float32)
            j = 1
            for source, n in enumerate(layout):
                for i in range(n):
                    m[j,5] = 1
                    m[j,10:14] = np.log1p([1, source, 1, i])
                    m[j,112] = i+1
                    j += 1
            r = CompactRow(np.zeros(1140,np.float32),m)
            r.layout = layout
            rows.append(r)
        sizes = [len(r.moves) for r in rows]
        logits = torch.randn(sum(sizes), requires_grad=True)
        dense = []
        for row, x in zip(rows, logits.split(sizes)):
            m = torch.from_numpy(expand(row.moves,row.layout))
            dense.append(model.hierarchical_scores(m, torch.zeros(len(m),dtype=torch.long),1,lambda mask:x))
        choices = [222, 1, 2, 7]
        dist = CompactDistribution(logits,rows,choices)
        ref = [torch.distributions.Categorical(logits=x) for x in dense]
        lp = torch.stack([d.logits[i] for d,i in zip(ref,choices)])
        entropy = torch.stack([d.entropy() for d in ref])
        from wb.rollout.sampler import behavior_logp
        sampled = behavior_logp(logits.detach(), sizes, choices, [r.layout for r in rows])
        torch.testing.assert_close(torch.tensor(sampled), lp)
        torch.testing.assert_close(dist.logp, lp)
        torch.testing.assert_close(dist.entropy, entropy)
        a,b = [torch.autograd.grad(x.sum(),logits)[0] for x in (lp+entropy,dist.logp+dist.entropy)]
        torch.testing.assert_close(a,b)
        self.assertEqual(select(logits.detach(), sizes,[r.layout for r in rows],True),
                         [int(x.argmax()) for x in dense])

    @torch.inference_mode()
    def test_shared_weights(self):
        from wb.rollout.inference.scorer import make_scorer
        for depth in (1, 3, 4):
            model = EmbeddingPolicy(1288, depth=depth)
            scorer = make_scorer(model)
            for sizes in [[5], [2, 4]]:
                model.net[0].weight.add_(.001)
                model.card_embedding.weight.add_(.01)
                c = torch.randn(len(sizes),1140)
                m = torch.randn(sum(sizes),148)
                m[:,108::4] = torch.arange(10)
                torch.testing.assert_close(scorer(c,m,sizes), _project(model,c,m,sizes,None))

    def test_native_bounds(self):
        from wb.environment.native_env import lib
        if not hasattr(lib, "wb_prepare"):
            self.skipTest("rebuild C++ library")
        m, table = torch.zeros(1,148), torch.randn(8,8)
        out = torch.zeros(218)
        def run(capacity):
            return lib.wb_prepare(m.data_ptr(),148,table.data_ptr(),8,out.data_ptr(),capacity)
        self.assertFalse(run(217))
        self.assertTrue(run(218))
        for invalid in (8, -1, float("nan"), .25):
            m[0,108] = invalid
            self.assertFalse(run(218))

    def test_project_material_deltas(self):
        model = EmbeddingPolicy(1288)
        with torch.no_grad():
            model.card_embedding.weight[0].fill_(.12)
        layouts = [(8, 3), (), (2,)]
        raw, full = [], []
        for layout in layouts:
            m = np.zeros((sum(layout)+2,148),np.float32)
            j = 1
            for source,n in enumerate(layout):
                for material in range(n):
                    m[j,5] = 1
                    m[j,10:14] = np.log1p([1,source,1,material])
                    m[j,36:44] = material
                    m[j,112:116] = material+1
                    j += 1
            raw.append(m)
            full.append(expand(m,layout))
        c = torch.randn(3,1140)
        sizes = list(map(len,full))
        ref = _project(model,c,torch.tensor(np.concatenate(full)),sizes,None)
        y = _project(model,c,torch.tensor(np.concatenate(raw)),sizes,None,layouts)
        torch.testing.assert_close(y,ref,rtol=1e-4,atol=2e-6)
        grads = [torch.autograd.grad(z.mean(),tuple(model.parameters())) for z in (ref,y)]
        for a,b in zip(*grads):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-6)
