# WHY: Apply transposed weight operators to classifier-derived directions, preserving spatial structure without running the network.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def adj(T,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    # T is a weight-derived direction, never a forward activation.
    n,co,ho,wo=T.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    og=co//groups; ig=ci//groups
    for ky in range(K.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+ky*dilation
        oy=np.flatnonzero((ys>=0)&(ys<hi)); iy=ys[oy]
        for kx in range(K.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+kx*dilation
            ox=np.flatnonzero((xs>=0)&(xs<wi)); ix=xs[ox]
            for g in range(groups):
                sub=T[:,g*og:(g+1)*og][:,:,oy][:,:,:,ox]
                v=np.einsum("nohw,oi->nihw",sub,K[g*og:(g+1)*og,:,ky,kx],optimize=True)
                out[:,g*ig:(g+1)*ig,iy[:,None],ix[None,:]]+=v
    return out
A=np.asarray(W["fc2_w"]);A=A-A.mean(axis=0)
B=np.asarray(W["fc1_w"])
out={}
for mode in ["signed","rectified"]:
    for seed in ["uniform","central"]:
        D=A@B if mode=="signed" else np.maximum(A,0)@B
        T=np.zeros((8,128,8,8))
        if seed=="uniform":T[:]=D[:,:,None,None]/64
        else:T[:,:,3:5,3:5]=D[:,:,None,None]/4
        for i,shape,stride,pad,dil,groups in [
            (6,(128,8,8),1,(3,0),1,1),
            (5,(96,8,8),1,(0,3),1,1)
        ]:
            if mode=="rectified":T=np.maximum(T,0)
            T=adj(T,np.asarray(W[f"conv{i}_w"]),shape,stride,pad,dil,groups)
        if mode=="rectified":T=np.maximum(T,0)
        T=T+adj(T,np.asarray(W["conv4_w"]),(96,8,8),pad=(1,1),groups=4)
        T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
        for i,shape,stride,pad,dil in [
            (3,(64,16,16),1,(2,2),2),
            (2,(32,32,32),2,(2,1),1),
            (1,(3,64,64),2,(1,2),1)
        ]:
            if mode=="rectified":T=np.maximum(T,0)
            T=adj(T,np.asarray(W[f"conv{i}_w"]),shape,stride,pad,dil)
        out[mode+"_"+seed]=T
        print("\n",mode,seed)
        for u in range(8):
            z=T[u]/np.std(T[u])
            mid=z[:,16:48,16:48].mean(axis=(1,2))
            avg=z.mean(axis=(1,2))
            smooth=gaussian_filter(z,sigma=(0,2,2))
            print(u,"mean RGB",avg,"center RGB",mid,"smooth fraction",np.std(smooth)/np.std(z))
np.savez("/work/spatial_weight_adjoints.npz",**out)
