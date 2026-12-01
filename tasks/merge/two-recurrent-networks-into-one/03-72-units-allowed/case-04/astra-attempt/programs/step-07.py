# WHY: Preserve the analytically constructed candidate unchanged and verify tensor constraints.
import numpy as np
import shutil
shutil.copyfile('/work/shared_linear.npz','/work/answer.npz')
D=np.load('/work/answer.npz')
shapes={'W_ih':(216,8),'W_hh':(216,72),'b_ih':(216,),'b_hh':(216,),'V':(8,72),'c':(8,)}
assert set(D.files)==set(shapes)
for k,shape in shapes.items():
    a=D[k]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e8
    print(k,a.shape,a.dtype,'maximum magnitude',np.abs(a).max())
print('Copied unchanged candidate to /work/answer.npz')
