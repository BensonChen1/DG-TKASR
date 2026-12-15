import math
import unittest
import torch
from madvit_faithful.rwkv import TemporalPredictor, partition, unpartition
from madvit_faithful.source_bridge import FeatureCapture
from madvit_faithful.data import Clips


class TestComponents(unittest.TestCase):
    def test_partition_roundtrip(self):
        x = torch.randn(2, 16, 3)
        torch.testing.assert_close(unpartition(partition(x, 4, 2), 4, 2), x)

    def test_temporal_forward_backward(self):
        torch.manual_seed(3)
        net=TemporalPredictor(student_dim=4,teacher_dim=6,hidden_dim=8,
                              depth=2,grid=2,window=1,branches='both',mask_ratio=0.3)
        x=torch.randn(1,3,4,4,requires_grad=True)
        g=torch.randn(1,3,4,requires_grad=True)
        out=net(x,g)
        self.assertEqual(out['patch'].shape,(1,4,6))
        self.assertEqual(out['global'].shape,(1,6))
        (out['patch'].square().mean()+out['global'].square().mean()).backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(g.grad)

    def test_causality(self):
        torch.manual_seed(5)
        net=TemporalPredictor(student_dim=4,teacher_dim=6,hidden_dim=8,
                              depth=1,grid=2,window=1,branches='both',mask_ratio=0).eval()
        x=torch.randn(1,2,4,4)
        g=torch.randn(1,2,4)
        a=net(x,g)
        b=net(torch.cat([x,torch.randn(1,1,4,4)],1),torch.cat([g,torch.randn(1,1,4)],1),return_all=True)[1]
        torch.testing.assert_close(a['patch'],b['patch'])
        torch.testing.assert_close(a['global'],b['global'])

    def test_clip_boundary(self):
        video=[{'name':'one','frames':[str(i) for i in range(8)]},
               {'name':'two','frames':[str(i+50) for i in range(8)]}]
        ds=Clips(video,lambda x,flip=False:x,history=3,stride=1,shift=1,sample_step=1)
        for i in range(len(ds)):
            vi, hist, target=ds.indices(i)
            self.assertTrue(all(video[vi]['frames'][j] for j in hist+[target]))
            self.assertLess(target,len(video[vi]['frames']))
