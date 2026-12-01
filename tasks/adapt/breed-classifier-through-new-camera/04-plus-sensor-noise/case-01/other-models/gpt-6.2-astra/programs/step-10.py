# WHY: Measure derivative and DC transfer of finite-aperture inverse kernels as weight operators.
import sys
sys.path.insert(0,'/work')
from inverse import *
mu,S,bl,m=setup(W)
u=wien(W,m)
w=W['conv1_w'].reshape(32,3,15)
A=W['cam_mix']*W['cam_gain'][0]
v=np.einsum('ica,cd->ida',u.reshape(w.shape),A)
for i in [0,1,2,5,7,8,9,11,15,17,18,20,23,27,31]:
    q=w[i].sum(0); q1=v[i].sum(0)
    g=np.array([ry@q,rx@q])
    h=np.array([ry@q1,rx@q1])
    print(i, "first moments", np.round(g,2), np.round(h,2), "gain", round(g@h/(g@g+.00001),3))
