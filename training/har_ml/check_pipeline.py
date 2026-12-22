"""Independent checks for time windows, missing-data exclusions, and saved split isolation."""
from pathlib import Path
import json, unittest
import numpy as np
from prepare import make_windows,protocol

class WindowChecks(unittest.TestCase):
    def synthetic(self):
        t=np.arange(2001,dtype=np.int64)*10000
        ids=np.arange(2001,dtype=np.int64)
        # A stable nonzero complex signal with known dimensions.
        b=np.tile(np.array([3,4]*192,dtype=np.int16),(len(t),1))
        return t,ids,b
    def test_shape_and_no_extrapolation(self):
        t,i,b=self.synthetic();w,s,e,c=make_windows(t,i,b,protocol())
        self.assertEqual(w.shape,(37,200,32));self.assertEqual(s[0],0);self.assertEqual(s[-1],18)
        self.assertTrue(np.allclose(w,1));self.assertEqual(e,[])
    def test_long_gap_is_not_interpolated(self):
        t,i,b=self.synthetic();keep=(t<5000000)|(t>5350000)
        w,s,e,c=make_windows(t[keep],i[keep],b[keep],protocol())
        self.assertTrue(any(x['reason']=='gap above interpolation limit' for x in e))
        self.assertTrue(all(not(start<5.35 and start+2>5) for start in s))
    def test_sequence_loss_is_not_silently_accepted(self):
        t,i,b=self.synthetic();w,s,e,c=make_windows(t,i*2,b,protocol())
        self.assertEqual(len(w),0)
        self.assertTrue(all(x['reason']=='too many missing sender IDs' for x in e))
    def test_mapping_skips_pilots_dc_and_other_ltf(self):
        p=protocol();k=p['selected_signed_subcarrier_indices'];idx=p['selected_complex_pair_indices']
        self.assertEqual(len(set(k)),32);self.assertEqual(len(set(idx)),32)
        self.assertFalse(set(k)&{-53,-25,-11,0,11,25,53,-1,1})
        self.assertTrue(all(64<=x<192 for x in idx))
    def test_saved_groups_and_training_only_normalization(self):
        root=Path(__file__).resolve().parent/'run_v1'
        a=np.load(root/'train.npz');b=np.load(root/'development.npz')
        self.assertFalse(set(a['trial_id'])&set(b['trial_id']))
        self.assertFalse(any('20261116' in x for x in np.concatenate([a['trial_id'],b['trial_id']])))
        self.assertTrue(np.isfinite(a['X']).all() and np.isfinite(b['X']).all())
        self.assertTrue(np.allclose(a['X'].mean(axis=(0,1)),0,atol=1e-4))
        self.assertTrue(np.allclose(a['X'].std(axis=(0,1)),1,atol=1e-4))
        split=json.loads((root/'trial_splits.json').read_text())
        self.assertEqual(sum(x['split']=='final_test_reserved' for x in split),30)
        self.assertFalse((root/'final_test.npz').exists())
        for name,expected in [('train',30),('development',15)]:
            self.assertEqual(len(set((a if name=='train' else b)['trial_id'])),expected)

if __name__=='__main__':unittest.main()
