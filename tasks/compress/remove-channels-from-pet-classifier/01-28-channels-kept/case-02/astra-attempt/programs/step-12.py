# WHY: Freeze the weight-only selected design and verify submission constraints and its constant-coefficient identity.
import numpy as np, shutil, sys
sys.path.insert(0,'/work')
from affine_tensor import AffineProblem
from tensor_factor import mean_coeff,W,B,gam,beta
p=AffineProblem(degree=64)
coords=np.load('/work/refined_coords.npy')
d=p.calc(coords,True)
shutil.copyfile('/work/refined.npz','/work/answer.npz')
ans=np.load('/work/answer.npz')
shapes={'conv6_w':(28,128,7,1),'conv6_b':(28,),'fc1_w':(128,28),'fc1_b':(128,)}
assert set(ans.files)==set(shapes)
for key,shape in shapes.items():
    a=ans[key]
    assert a.shape==shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    print(key,a.shape,a.dtype,'maximum magnitude',float(np.max(np.abs(a))))
source_constant=W['fc1_b']+(B*gam[None,:])@mean_coeff(beta/gam)
compressed_constant=ans['fc1_b']+ans['fc1_w']@mean_coeff(d['t'])
print('constant coefficient identity max error',
      np.max(np.abs(source_constant-compressed_constant)))
print('relative squared tensor residual',d['loss']/p.const)
print('No network executions or photograph accuracy tests were performed.')
