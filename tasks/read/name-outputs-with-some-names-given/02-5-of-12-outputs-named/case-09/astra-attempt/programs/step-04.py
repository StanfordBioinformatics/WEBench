# WHY: Form input-side structural coefficient maps by transposing supplied
# weight operators onto classifier-derived directions. These are weight
# products, not forward activations or responses to image inputs.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def adjoint(D, w, shape, stride=1, pad=(0,0), dilation=1, groups=1):
    n,co,hh,ww=D.shape
    ci=shape[0]; hi,wi=shape[1:]
    out=np.zeros((n,ci,hi,wi))
    opg=co//groups; ipg=ci//groups
    for ky in range(w.shape[2]):
        yy=np.arange(hh)*stride-pad[0]+ky*dilation
        iy=np.where((yy>=0)&(yy<hi))[0]
        if not len(iy):continue
        for kx in range(w.shape[3]):
            xx=np.arange(ww)*stride-pad[1]+kx*dilation
            ix=np.where((xx>=0)&(xx<wi))[0]
            if not len(ix):continue
            for g in range(groups):
                ds=D[:,g*opg:(g+1)*opg,iy[0]:iy[-1]+1,ix[0]:ix[-1]+1]
                z=np.einsum("nohw,oi->nihw",ds,w[g*opg:(g+1)*opg,:,ky,kx],optimize=True)
                out[:,g*ipg:(g+1)*ipg,yy[iy[0]]:yy[iy[-1]]+1:stride,xx[ix[0]]:xx[ix[-1]]+1:stride]+=z
    return out
def scale(D,clip):
    if clip:D=np.maximum(D,0)
    return D/(np.linalg.norm(D.reshape(12,-1),axis=1)[:,None,None,None]+1e-20)
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
head=F@np.asarray(W["fc1_w"])
out={}
for seed in ["center","uniform"]:
    for clip in [False,True]:
        d=head.copy()
        if clip:d=np.maximum(d,0)
        p=np.zeros((8,8))
        if seed=="center":p[3:5,3:5]=.25
        else:p[:]=1/64
        D=d[:,:,None,None]*p[None,None]
        D=scale(D,False)
        D=scale(adjoint(D,np.asarray(W["conv6_w"]),(128,8,8),pad=(3,0)),clip)
        D=scale(adjoint(D,np.asarray(W["conv5_w"]),(96,8,8),pad=(0,3)),clip)
        D=scale(D+adjoint(D,np.asarray(W["conv4_w"]),(96,8,8),pad=(1,1),groups=4),clip)
        D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
        D=scale(adjoint(D,np.asarray(W["conv3_w"]),(64,16,16),pad=(2,2),dilation=2),clip)
        D=scale(adjoint(D,np.asarray(W["conv2_w"]),(32,32,32),stride=2,pad=(2,1)),clip)
        D=scale(adjoint(D,np.asarray(W["conv1_w"]),(3,64,64),stride=2,pad=(1,2)),False)
        out[f"{seed}_{clip}"]=D
        smooth=gaussian_filter(D,(0,0,3,3))
        print("\n",seed,clip,"RGB sum; center RGB mean scaled 1e3")
        print(np.c_[D.sum((2,3)),smooth[:,:,20:44,20:44].mean((2,3))*1e3])
        print("Structural luminance signs, coarse central coefficient map:")
        for u in range(12):
            a=smooth[u].sum(0).reshape(16,4,16,4).mean((1,3))
            z=np.max(np.abs(a))+1e-20
            chars=" .:-=+*#%@"
            idx=np.clip(((a/z+1)*4.5).astype(int),0,9)
            print("unit",u)
            print("\n".join("".join(chars[k] for k in row) for row in idx))
np.savez("/work/spatial_weight_products.npz",**out)
