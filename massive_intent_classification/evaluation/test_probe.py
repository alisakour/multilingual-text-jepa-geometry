"""CPU checks for the split audit, tuning, predictions and layer summaries."""
import unittest
import numpy as np
import pandas as pd
from evaluate_intents import LANGS, audit_splits, score_probe, shifts, metrics, preprocess, CS

class ProbeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(12)
        self.splits={};self.features={};start=0
        for split,n in [('train',90),('dev',30),('test',30)]:
            y=np.arange(n)%3
            self.splits[split]=pd.DataFrame(dict(id=np.arange(start,start+n).astype(str),intent=y.astype(str),**{f'stmt_{l}':[f'{l} {i}' for i in range(n)] for l in LANGS}))
            self.features[split]=np.eye(3)[y]+rng.normal(0,.03,(n,3));start+=n
        self.counts={s:len(d) for s,d in self.splits.items()}

    def test_split_validation(self):
        self.assertEqual(len(audit_splits(self.splits,self.counts)),3)
        self.splits['test'].loc[0,'id']=self.splits['train'].loc[0,'id']
        with self.assertRaises(ValueError):audit_splits(self.splits,self.counts)

    def test_centering(self):
        train=np.array([[2.,1.],[4.,3.]])
        dev=np.array([[5.,2.]])
        test={'ar':np.array([[3.,5.]])}
        x,v,z=preprocess(train,dev,test,centered=True)
        np.testing.assert_allclose(x,[[-2**-.5,-2**-.5],[2**-.5,2**-.5]])
        np.testing.assert_allclose(v,[[1.,0.]])
        np.testing.assert_allclose(z['ar'],[[0.,1.]])
        a,b,c=preprocess(train,dev,{'ar':test['ar']+500},centered=True)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,v)

    def test_probe(self):
        tests={l:self.features['test'] for l in LANGS}
        s,t,p=score_probe(self.features['train'],self.features['dev'],tests,self.splits,'test','cls',9,'raw')
        self.assertEqual((len(s),len(t),len(p)),(4,len(CS),120))
        self.assertEqual(sum(x['selected'] for x in t),1)
        self.assertTrue(all(x['accuracy']==100 and x['macro_f1']==100 for x in s))
        scores=pd.DataFrame(s+[dict(x,layer=12) for x in s]);d=shifts(scores)
        self.assertEqual(len(d),4)
        self.assertTrue((d.accuracy_shift_pp==0).all())
        self.assertTrue((d.macro_f1_shift_pp==0).all())
        for lang in LANGS:
            rows=[x for x in p if x['language']==lang]
            m=metrics([x['intent'] for x in rows],[x['prediction'] for x in rows],['0','1','2'])
            self.assertEqual(m['accuracy'],100)

if __name__=='__main__':unittest.main()
