# WHY: Build camera-operator Gram matrices and solve weight-only filter projections.
# No images are generated and no network is evaluated.
import numpy as np
from scipy.linalg import solve
W=np.load("/work/source_arrays.npz")
b=W["cam_blur"]; n=64
B=np.zeros((n,n))
for i in range(n):
    for j,w in zip(range(-5,6),b):
        r=i+j
        if r<0: r=-r
        if r>=n: r=2*n-2-r
        B[i,r]+=w

def axis_gram(C, offsets, centers):
    inds=centers[:,None]+np.asarray(offsets)[None,:]
    valid=(inds>=0)&(inds<n)
    inds=inds.clip(0,n-1)
    result=[]
    for Q in [B@C@B.T, B@C, C]:
        mat=Q[inds[:,:,None],inds[:,None,:]]
        result.append((mat*valid[:,:,None]*valid[:,None,:]).mean(0))
    return result

scales=2.0**np.arange(-1,6.001,.25)
sw=np.ones(len(scales)); sw[[0,-1]]=.5;sw/=sw.sum()
dist=np.arange(n)[:,None]-np.arange(n)[None,:]
mats={}
for mode,centers in [("interior",np.array([32])),("border",np.arange(0,n,2))]:
    H=np.zeros((15,15));G=H.copy();J=H.copy()
    for s,a in zip(scales,sw):
        C=np.exp(-dist**2/(2*s*s))
        yh,xh,jh=axis_gram(C,range(-1,2),centers)
        yw,xw,jw=axis_gram(C,range(-2,3),centers)
        H+=a*np.kron(yh,yw)
        G+=a*np.kron(xh,xw)
        J+=a*np.kron(jh,jw)
    mats[mode]=(H,G,J)
k=W["conv1_w"].reshape(96,15)
for mode,(H,G,J) in mats.items():
    for dc in [False,True]:
        T=solve(H,G,assume_a="pos")
        if dc:
            v=solve(H,np.ones(15),assume_a="pos")
            T+=np.outer(v,(np.ones(15)-T.sum(0)))/v.sum()
        kp=k@T.T
        err=np.trace(kp@H@kp.T-2*kp@G@k.T+k@J@k.T)
        base=np.trace(k@H@k.T-2*k@G@k.T+k@J@k.T)
        scale=np.sqrt(np.einsum("ij,jk,ik->i",kp,H,kp)/np.einsum("ij,jk,ik->i",k,J,k))
        print(mode,"DC",dc,"err/base",err,base,"weight norm",np.linalg.norm(kp),
              "max",abs(kp).max(),"per-color norm ratio range",scale.min(),scale.max())
        print("T:\n",np.round(T.reshape(3,5,3,5)[1,2],3))
        np.save("/work/T1_"+mode+("_dc" if dc else "")+".npy",T)
np.savez("/work/camera_grams.npz", B=B, scales=scales, sw=sw,
         **{mode+"_"+name:mat for mode,seq in mats.items() for name,mat in zip(["H","G","J"],seq)})
