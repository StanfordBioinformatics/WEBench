# WHY: Visualize class-weight directions by backward tensor products, not by forward inference or activation optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def transpose_kernel(D, T, shape, stride=1, pad=(0,0), dil=1, groups=1):
    # D is a weight-derived coefficient tensor; return its adjoint through a kernel.
    O,H,Wd=D.shape
    I,HI,WI=shape
    R=np.zeros(shape)
    Og=O//groups
    Ig=I//groups
    for kh in range(T.shape[2]):
        iy=np.arange(H)*stride-pad[0]+kh*dil
        oy=np.flatnonzero((iy>=0)&(iy<HI)); iy=iy[oy]
        for kw in range(T.shape[3]):
            ix=np.arange(Wd)*stride-pad[1]+kw*dil
            ox=np.flatnonzero((ix>=0)&(ix<WI)); ix=ix[ox]
            for g in range(groups):
                block=D[g*Og:(g+1)*Og][:,oy][:,:,ox]
                v=np.einsum("oi,ohw->ihw",T[g*Og:(g+1)*Og,:,kh,kw],block,optimize=True)
                R[g*Ig:(g+1)*Ig,iy[:,None],ix[None,:]]+=v
    return R
def backproject(v):
    D=np.zeros((128,8,8))
    D[:,3:5,3:5]=np.maximum(v,0)[:,None,None]/4
    D=np.maximum(transpose_kernel(D,W["conv6_w"],(128,8,8),pad=(3,0)),0)
    D=np.maximum(transpose_kernel(D,W["conv5_w"],(96,8,8),pad=(0,3)),0)
    D=np.maximum(D+transpose_kernel(D,W["conv4_w"],(96,8,8),pad=(1,1),groups=4),0)
    D=np.repeat(np.repeat(D,2,axis=1),2,axis=2)/4
    D=np.maximum(transpose_kernel(D,W["conv3_w"],(64,16,16),pad=(2,2),dil=2),0)
    D=np.maximum(transpose_kernel(D,W["conv2_w"],(32,32,32),stride=2,pad=(2,1)),0)
    return transpose_kernel(D,W["conv1_w"],(3,64,64),stride=2,pad=(1,2))
A=np.array(W["fc2_w"]); A-=A.mean(0)
directions=A@np.array(W["fc1_w"])
imgs=np.array([backproject(v) for v in directions])
smoothed=gaussian_filter(imgs,sigma=(0,0,1.5,1.5))
np.savez("/work/backprojected_weights.npz",images=imgs,smoothed=smoothed,directions=directions)
chars=" .,:;irsXA253hMHGS#9B&@"
for u,im in enumerate(smoothed):
    tiny=im.reshape(3,16,4,16,4).mean((2,4))
    gray=tiny.mean(0)
    lo,hi=np.percentile(gray,[2,98])
    codes=np.clip((gray-lo)/(hi-lo)*(len(chars)-1),0,len(chars)-1).astype(int)
    print("\nUNIT",u,"RGB means",im.mean((1,2)),"RGB SD",im.std((1,2)))
    print("center RGB",im[:,20:44,20:44].mean((1,2)))
    print("\n".join("".join(chars[c] for c in row) for row in codes))
    print("coarse R-B")
    rb=(tiny[0]-tiny[2]).reshape(8,2,8,2).mean((1,3))
    print(rb/np.max(np.abs(rb)))
