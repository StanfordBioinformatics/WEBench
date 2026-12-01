# WHY: Write the analytically derived camera-adapted network without fitting to network behaviour.
import numpy as np
Z=np.load('/work/source_weights.npz')
R=np.load('/work/reconstruction.npz')
answer={k: np.array(Z[k],dtype=np.float64,copy=True) for k in Z.files if k!='cam_resp'}
A=Z['conv1_w'].reshape(96,12)
answer['conv1_w']=(A@R['T']).reshape(96,3,2,2)
answer['bn1_mean']=Z['bn1_mean']-A@R['e']
assert len(answer)==35
for k,x in answer.items():
    assert x.dtype==np.float64 and np.all(np.isfinite(x))
    assert np.max(np.abs(x))<=1e6
    if k.endswith('_var'):
        assert np.all(x>=0)
np.savez('/work/answer.npz',**answer)
# Matrix identities verify offset bookkeeping without evaluating any input.
B=answer['conv1_w'].reshape(96,12)
print("linear-map identity error",np.max(np.abs(B-A@R['T'])))
print("affine-offset identity error",
      np.max(np.abs(-answer['bn1_mean']-(A@R['e']-Z['bn1_mean']))))
print("submitted arrays",len(answer))
print("changed arrays",[k for k in answer if not np.array_equal(answer[k],Z[k])])
print("largest submitted magnitude",max(np.max(np.abs(x)) for x in answer.values()))
