# WHY: Copy the already-built input-law-balanced design to the required submission path and verify its tensors.
import numpy as np, shutil, hashlib
shutil.copyfile('/work/merge_colored.npz','/work/answer.npz')
expected={'W_ih':(132,8),'W_hh':(132,44),'b_ih':(132,),
          'b_hh':(132,),'V':(8,44),'c':(8,)}
with np.load('/work/answer.npz') as d:
    assert set(d.files)==set(expected)
    for k,shape in expected.items():
        a=d[k]
        assert a.shape==shape and a.dtype==np.float64
        assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e8
        print(k,a.shape,a.dtype)
    print('parameters',sum(d[k].size for k in expected))
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
