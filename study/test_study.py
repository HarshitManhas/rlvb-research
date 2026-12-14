"""Independent invariants for the research experiment."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from .tasks import HIST, SETS, layouts, bayes, oracle, public, evaluate, supervision
from .policy import Policy
from .train import TrainingSet, train, device_for, weights, METHODS
from .run import score


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.splits = layouts()
        cls.layout = cls.splits['train'][:3]
        cls.data = TrainingSet(cls.layout,torch.device("cpu"))

    def test_disjoint_families(self):
        seen=set()
        for key, counts in [('train',{1,2}),('new_layout',{1,2}),('singleton',{0}),('balanced',{3})]:
            rows=self.splits[key]
            actual=(SETS[rows-1].sum(2)==2).sum(1)
            self.assertEqual(set(actual), counts)
            for row in rows:
                self.assertNotIn(tuple(row),seen)
                seen.add(tuple(row))
                self.assertEqual(len(set(map(tuple, SETS[row-1].T))), 4)

    def test_noise_bayes_by_hand(self):
        row = np.array([[3,5,9,8]])
        post,_ = bayes(row,.1)
        np.testing.assert_allclose(post[0,2], [.45,.45,.05,.05])
        np.testing.assert_allclose(post[0,8], [.81,.09,.09,.01])
        np.testing.assert_allclose(post.sum(2),1.)

    def test_heldout_singleton_oracle(self):
        self.assertAlmostEqual(oracle(self.splits['singleton'],0),(.88+.88**2+2*.88**3)/4)
        self.assertAlmostEqual(oracle(self.splits['balanced'],0),.88**2)

    def test_terminal_and_belief_rewards(self):
        clean,_=bayes(self.layout,0)
        action, line=supervision(self.layout)
        for j,h in zip(*np.where(clean.sum(2)>0)):
            mask=int((clean[j,h]>0) @ (1<<np.arange(4)))
            self.assertEqual(line[j,h].argmax()+1,mask)
            if mask.bit_count()==1:
                self.assertEqual(action[j,h].argmax(),3+mask.bit_length())

    def test_exact_evaluation_of_known_agent(self):
        joint=np.zeros((len(self.layout),81,15,8))
        joint[:,:,14,4:]=.25
        for noise in (0.,.1):
            metrics=evaluate(self.layout,noise,joint)
            self.assertAlmostEqual(metrics['accuracy'],.25)
            self.assertAlmostEqual(metrics['probes'],0.)
            self.assertAlmostEqual(metrics['belief_mse'],0.)
            self.assertEqual(metrics['exact'],None if noise else 1.)

    def test_mask_and_candidate_relabeling(self):
        x=public(self.layout,'cpu').flatten(0,1)
        model=Policy().eval()
        with torch.no_grad():
            orig=model(x).exp().view(-1,15,8)
            perm=[2,1,0,3]
            changed=model(x[:,perm]).exp().view(-1,15,8)
        np.testing.assert_allclose(orig.sum((1,2)),1.,atol=1e-6)
        self.assertTrue((orig.sum(1)[:,:4][x[:,0,4:]!=0]==0).all())
        torch.testing.assert_close(changed.sum(1)[:,4:], orig.sum(1)[:,4:][:,perm])
        torch.testing.assert_close(changed.sum(1)[:,:4], orig.sum(1)[:,:4])

    def test_all_optimizers(self):
        for method in METHODS:
            model,log=train(self.data,method,7,2,16,8)
            self.assertTrue(np.isfinite(log[-1]["kl"]))
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            results=score(model,{"toy":(self.layout,self.data.x)})
            for row in results:
                self.assertLessEqual(row["discounted"],row["oracle"]+1e-6)

    def test_cuda_never_silently_falls_back(self):
        with patch("torch.cuda.is_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,'CUDA requested'):
                device_for('cuda')

    def test_credit(self):
        s=torch.tensor([[1., 2., 3.]])
        torch.testing.assert_close(weights(s,'grpo'),torch.tensor([[-.5,0.,.5]]))
        torch.testing.assert_close(weights(s,'em').sum(1),torch.ones(1))

    @unittest.skipUnless(torch.cuda.is_available(),"Requires NVIDIA GPU")
    def test_cuda_training(self):
        model,_ = train(TrainingSet(self.layout,device_for("cuda")),"grpo",7,2,16,8)
        self.assertTrue(all(p.is_cuda for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
