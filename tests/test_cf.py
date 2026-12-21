import unittest
import numpy as np
from src.cf import similarity,hybrid,predict
from src.evaluate import rank
import pandas as pd

class TestCF(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[1.,3,0],[2,4,3],[4,2,0],[1,0,0]])
    def test_metrics(self):
        for metric in ['cosine','pearson']:
            s=similarity(self.x,metric)
            self.assertAlmostEqual(s[0,1],1)
            self.assertEqual(s[0,2],0)
            self.assertFalse(s[3].any())
            self.assertFalse(s.diagonal().any())
    def test_predict(self):
        s=similarity(self.x,'cosine')
        u,i=np.array([0,3]),np.array([2,2])
        p=predict(self.x,s,u,i,[1],'U')
        self.assertEqual(p[0,0],2)
        self.assertTrue(np.isnan(p[0,1]))
        np.testing.assert_allclose(p,predict(self.x.T,s,i,u,[1],'I'))
    def test_mix(self):
        np.testing.assert_allclose(hybrid(np.array([5,np.nan,3]),np.array([3,2,np.nan]),.25),[3.5,2,3])
    def test_ranking(self):
        q=pd.DataFrame(dict(u=[0]*11,i=range(11),rating=[5]+[0]*10))
        metrics,_=rank(q,np.arange(11)[::-1])
        self.assertEqual(metrics['NDCG10'],1)
        self.assertEqual(metrics['P10'],.1)
