# WHY: Decompose the projected filter norms into a flat-color part and a spatial-detail part.
import sys
sys.path.insert(0,'/work')
from inverse import *
mu,S,bl,mat=setup(W)
u=wien(W,mat)
w=W['conv1_w'].reshape(32,45)
def flatpart(w):
    d=np.zeros_like(w).reshape(32,3,15)
    d[:,:,:]=w.reshape(32,3,15).mean(2,keepdims=True)
    return d.reshape(32,45)
wf=flatpart(w); wh=w-wf
m=mat
uh=np.linalg.solve(m['ZZ0']+m['NN'],m['ZS']@wh.T).T
uf=u-uh
A=W['cam_gain'][0]*W['cam_mix']
dcerr=(u.reshape(32,3,15).sum(2)@A-w.reshape(32,3,15).sum(2))
print("DC error RMS red green blue",np.mean(dcerr**2,0)**.5)
print("i, detail fraction of sqnorm, estimator relative detail norm, DC-transfer error norm")
for i,vs in enumerate(zip(ip(wh,m['SS'],wh)/ip(w,m['SS'],w),
                            np.sqrt(ip(uh,m['ZZ0']+m['NN'],uh)/ip(wh,m['SS'],wh)),np.linalg.norm(dcerr,axis=1))):
    print(i,np.round(vs,3))
