
import numpy as np
def adjoint(v,K,out_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,h,w=v.shape; ci=K.shape[1]*groups
    z=np.zeros((n,ci,*out_hw))
    for g in range(groups):
        vo=v[:,g*co//groups:(g+1)*co//groups]
        kg=K[g*co//groups:(g+1)*co//groups]
        for ky in range(K.shape[2]):
            iy=np.arange(h)*stride-pad[0]+ky*dilation
            vy=np.flatnonzero((iy>=0)&(iy<out_hw[0]))
            for kx in range(K.shape[3]):
                ix=np.arange(w)*stride-pad[1]+kx*dilation
                vx=np.flatnonzero((ix>=0)&(ix<out_hw[1]))
                part=np.einsum("nohw,oi->nihw",vo[:,:,vy[:,None],vx],kg[:,:,ky,kx],optimize=True)
                for yy,y in enumerate(vy):
                    z[:,g*ci//groups:(g+1)*ci//groups,iy[y],ix[vx]]+=part[:,:,yy,:]
    return z
def reverse(W,H,contrast=False,normalize=False):
    v=np.zeros((len(H),128,8,8))
    v[:,:,3:5,3:5]=H[:,:,None,None]/4
    levels={}
    for i in [6,5,4,3,2,1]:
        K=W[f"conv{i}_w"].copy()
        if normalize: K/=np.sqrt(np.sum(K*K,axis=(1,2,3),keepdims=True))
        if i==6: v=adjoint(v,K,(8,8),pad=(3,0))
        if i==5: v=adjoint(v,K,(8,8),pad=(0,3))
        if i==4: v=v+adjoint(v,K,(8,8),pad=(1,1),groups=4)
        if i==3:
            v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
            v=adjoint(v,K,(16,16),pad=(2,2),dilation=2)
        if i==2: v=adjoint(v,K,(32,32),stride=2,pad=(2,1))
        if i==1: v=adjoint(v,K,(64,64),stride=2,pad=(1,2))
        levels[f"l{i}"]=v.copy()
        if i>1:
            if contrast: v-=v.mean(0,keepdims=True)
            v=np.maximum(v,0)
            v/=np.sqrt(np.mean(v*v,axis=(1,2,3),keepdims=True))+1e-12
    return levels
