# WHY: Build a data-free, DC-preserving, norm-preserving projection of the first-layer weights.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
v=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel=np.flatnonzero(np.abs(pos[:,1])<=1)
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]
N=512
freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2
alphas=[2.55,2.95,2.95]
scales=np.array([2.8,.077,.077])
Cs=[]
covgrids=[]
for alpha in alphas:
    psd=(r2+(2*np.pi/128)**2)**(-alpha/2)*np.exp(-.25**2*r2)
    cg=np.fft.ifft2(psd).real
    cg/=cg[0,0]
    covgrids.append(cg)
    Cs.append(cg[dy%N,dx%N])
C=np.array(Cs)
Ct=C[:,sel][:,:,sel]
T=np.array([np.linalg.solve(c[np.ix_(sel,sel)],c[sel]) for c in C])
q=np.array([np.linalg.solve(c,np.ones(9)) for c in Ct])
q/=q.sum(axis=1,keepdims=True)
dc=v.sum(axis=2)
p=np.einsum("oki,kji->okj",v,T)
p+=(dc-p.sum(axis=2))[:,:,None]*q[None,:,:]
dpart=dc[:,:,None]*q[None,:,:]
ac=p-dpart
Es=np.einsum("oki,kij,okj,k->o",v,C,v,scales)
Ed=np.einsum("oki,kij,okj,k->o",dpart,Ct,dpart,scales)
Ea=np.einsum("oki,kij,okj,k->o",ac,Ct,ac,scales)
assert np.all(Es>Ed)
gains=np.sqrt((Es-Ed)/Ea)
vp=dpart+gains[:,None,None]*ac
wt=np.einsum("kc,okuv->ocuv",Q,vp.reshape(32,3,3,3))
np.savez("/work/baseline.npz",conv1_w=wt.astype(np.float64),conv1_b=z["conv1_b"].astype(np.float64))
np.savez("/work/answer.npz",conv1_w=wt.astype(np.float64),conv1_b=z["conv1_b"].astype(np.float64))
np.savez("/work/projection_design.npz",Q=Q,pos=pos,sel=sel,C=C,Ct=Ct,q=q,
         scales=scales,source_modes=v,baseline_modes=vp,dc_part=dpart,
         covgrids=np.array(covgrids),gains=gains)
Et=np.einsum("oki,kij,okj,k->o",vp,Ct,vp,scales)
cross=np.einsum("oki,kij,okj,k->o",vp,C[:,sel,:],v,scales)
relerr=(Es+Et-2*cross)/Es
print("filter: gain on zero-DC part, normalized correlation, relative squared weight-metric error")
for o in range(32):
    print(o,*np.round([gains[o],cross[o]/np.sqrt(Es[o]*Et[o]),relerr[o]],4))
print("Max RGB DC error:",np.max(np.abs(w.sum(axis=(2,3))-wt.sum(axis=(2,3)))))
print("Max relative quadratic-norm error:",np.max(np.abs(Et/Es-1)))
print("Max absolute weight:",np.max(np.abs(wt)))
print("Bias unchanged:",np.array_equal(z["conv1_b"],np.load("/work/answer.npz")["conv1_b"]))
