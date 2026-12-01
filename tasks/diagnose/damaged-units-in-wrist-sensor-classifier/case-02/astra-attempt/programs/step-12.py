# WHY: Verify a candidate untouched row against float32 uniform-initialization arithmetic and inspect local computation tools.
import numpy as np
z=np.load('/work/source.npz'); row=z['W2'][169]; bias=z['b2'][169]
bound=np.float32(1/np.sqrt(12))
np.set_printoptions(precision=10,suppress=True)
for val in np.r_[row,bias]:
    q=(val+float(bound))/(2*float(bound))*2**24
    near=np.arange(round(q)-3,round(q)+4)
    u=near.astype(np.float32)/np.float32(2**24)
    sep=(u*np.float32(2*bound)-bound).astype(np.float32)
    fma=(u.astype(float)*float(np.float32(2*bound))-float(bound)).astype(np.float32)
    print(val,'q',q,'separate matches',near[sep==val],'fma matches',near[fma==val])
try:
    import subprocess, shutil
    print('compiler:',shutil.which('g++'),shutil.which('gcc'))
except ImportError as e:
    print(e)
try:
    import z3
    print('z3 available')
except ImportError:
    print('z3 unavailable')
