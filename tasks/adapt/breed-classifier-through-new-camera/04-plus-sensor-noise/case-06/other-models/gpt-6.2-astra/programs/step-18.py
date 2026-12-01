# WHY: Calculate a constrained spatial correction to conv2 by aligning composed linear kernels, and measure its size in weight space.
src=r'''
import numpy as np
from scipy.linalg import solve
import metric as m,comp
def adjust(W,M,c,wp):
    # Per-input-channel correction of the signed kernel composition. Leave DC fixed, keep an identity
    # ridge because the actual intervening operation is rectified, and only take a partial correction.
    GX,GXY,GS,GN=comp.grams(W,M,c,wp)
    W2=W['conv2_w'];out=W2.copy().reshape(64,32,15)
    for j in range(32):
        J=slice(j*15,(j+1)*15)
        B=GXY[J,J];A=GS[J,J]+GN[J,J]
        R=A+np.eye(15)*(.36*c['n0'][j]**2)
        inv=solve(R,np.eye(15),assume_a='pos');u=np.sum(inv,axis=1)
        N=inv-np.outer(u,u)/np.sum(u)
        v=out[:,j,:]
        delta=(v@(B-A))@N
        delta*=.53
        size=np.linalg.norm(v,axis=1)
        delta*=np.minimum(1,.22*size/np.maximum(1.e-8,np.linalg.norm(delta,axis=1)))[:,None]
        v+=delta
    return out.reshape(W2.shape)
'''
open('/work/redistribute.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,exposure as e,redistribute as r
M=m.setup(W,False);c=e.build(W,M);wp,bp,g=d.finish1(c)
V=r.adjust(W,M,c,wp);C=V-W['conv2_w']
print('tap redistribution: delta norm relative',np.linalg.norm(C)/np.linalg.norm(V),'largest DC change',abs(C.sum(axis=(2,3))).max())
print('fractional change by first-layer channel',np.sqrt(np.sum(C*C,axis=(0,2,3))/np.sum(V*V,axis=(0,2,3))).round(2))
