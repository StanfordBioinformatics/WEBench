# WHY: Aggregate only saved EXECUTE results and inspect submitted weights and box bounds; no network is evaluated and no weights are changed.
from pathlib import Path
import numpy as np, hashlib
exec(compile(Path('/work/summarize_validation.py').read_text(),'final saved-output summary','exec'))
S=np.load('/work/source_arrays.npz')
A=np.load('/work/answer.npz')
expected={'V':(88,128),'d':(88,),'C':(12,88),'e':(12,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    x=A[name]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(abs(x))<=1e12
    print(name,'shape',x.shape,'dtype',x.dtype,'max_abs',np.max(abs(x)))
lo,hi=S['box_lo'],S['box_hi']
V,d=A['V'][77:],A['d'][77:]
bounds=np.maximum(V,0)@lo+np.minimum(V,0)@hi+d
print('affine units global lower bounds',bounds)
order=np.load('/work/validation_order.npy')[:400]
print('distinct validation indices',len(np.unique(order)))
print('answer sha256',hashlib.sha256(Path('/work/answer.npz').read_bytes()).hexdigest())
