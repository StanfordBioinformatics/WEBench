# WHY: Contract downstream kernels backward with weight-derived class directions, retaining spatial boundary structure.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
F=z["fc2_w"]-z["fc2_w"].mean(0)
pos=lambda x:np.maximum(x,0)
def transpose_axis(v,K,axis):
    # K: output channel, input channel, kernel offset. This is a weight contraction.
    n,co,h,w=v.shape
    ans=np.zeros((n,K.shape[1],h,w))
    for k in range(K.shape[2]):
        shift=k-K.shape[2]//2
        if axis==2:
            dest=slice(max(0,shift),min(h,h+shift))
            src=slice(max(0,-shift),min(h,h-shift))
            ans[:,:,dest,:]+=np.einsum("oi,nohw->nihw",K[:,:,k],v[:,:,src,:],optimize=True)
        else:
            dest=slice(max(0,shift),min(w,w+shift))
            src=slice(max(0,-shift),min(w,w-shift))
            ans[:,:,:,dest]+=np.einsum("oi,nohw->nihw",K[:,:,k],v[:,:,:,src],optimize=True)
    return ans
yy,xx=np.mgrid[:8,:8]
out={}
for pool in ["uniform","broadcenter","center"]:
    if pool=="uniform": p=np.ones((8,8))
    elif pool=="broadcenter": p=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/12)
    else: p=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/3)
    p=p/p.sum()
    for centered in [False,True]:
        for leak in [0.,.25,.5,1.]:
            def gate(t):
                if centered: t=t-t.mean(0,keepdims=True)
                return pos(t)+leak*np.minimum(t,0)
            H=gate(F)@z["fc1_w"]
            T=gate(H)[:,:,None,None]*p[None,None]
            T=transpose_axis(T,z["conv6_w"][:,:,:,0],2)
            T=transpose_axis(gate(T),z["conv5_w"][:,:,0,:],3)
            D=T.sum((2,3))
            D-=D.mean(0)
            D/=np.linalg.norm(D,axis=1,keepdims=True)
            key=f"{pool}_c{int(centered)}_l{leak}"
            out[key]=D
            coefs=[]
            for mu in [.35,.5]:
                r=b+mu*M.sum(1)
                X=np.c_[np.ones(96),D.T]
                P=np.zeros((16,17));P[:,1:]=np.eye(16)*np.sqrt(.2)
                c=np.linalg.lstsq(np.r_[X,P],np.r_[r,np.zeros(16)],rcond=None)[0][1:]
                coefs.append(c)
            print(key,"mu.35",np.argsort(coefs[0])[:4].tolist(),
                  "mu.5",np.argsort(coefs[1])[:4].tolist(),
                  "coef.5",np.round(coefs[1],2))
np.savez("/work/directions_spatial.npz",**out)
