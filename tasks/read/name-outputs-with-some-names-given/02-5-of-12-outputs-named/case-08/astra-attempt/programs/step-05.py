# WHY: Form spatial transpose-products of weight tensors. These are static compound filters, not outputs or activations for any input.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def adjoint_kernel(D,K,stride=1,dilation=1,groups=1):
    n,o,h,w=D.shape
    oo,ip,kh,kw=K.shape
    out=np.zeros((n,ip*groups,(h-1)*stride+dilation*(kh-1)+1,(w-1)*stride+dilation*(kw-1)+1))
    op=o//groups
    for g in range(groups):
        X=D[:,g*op:(g+1)*op].transpose(0,2,3,1).reshape(-1,op)
        for y in range(kh):
            for x in range(kw):
                Z=(X@K[g*op:(g+1)*op,:,y,x]).reshape(n,h,w,ip).transpose(0,3,1,2)
                out[:,g*ip:(g+1)*ip,y*dilation:y*dilation+h*stride:stride,x*dilation:x*dilation+w*stride:stride]+=Z
    return out
def normalize(D):
    return D/np.maximum(np.linalg.norm(D.reshape(len(D),-1),axis=1),1e-12)[:,None,None,None]
F=np.array(W["fc2_w"])
groups=[[0,3,4],[1,2,7],[5,6,8],[9,10,11]]
props=np.load("/work/static_signatures.npz")["properties"]
saved={}
for mode in ["signed","positive_direction","group_contrast"]:
    H=F.copy()
    if mode=="group_contrast":
        for g in groups:
            H[g]-=F[g].mean(axis=0)
    D=(H@np.array(W["fc1_w"]))[:,:,None,None]
    for i in [6,5,4,3,2,1]:
        if mode!="signed":
            D=np.maximum(D,0)
        if i==3:
            D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
        if i==1:
            Q=D.sum(axis=(2,3))
            Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
            Z=Q@props
            Z=(Z-Z.mean(axis=0))/np.maximum(Z.std(axis=0),1e-12)
            print(mode,"conv1 coefficient signature: R,G,B; texture; colour-energy\n",Z)
            saved[mode+"_channels"]=Q
        E=adjoint_kernel(D,np.array(W[f"conv{i}_w"]),stride=2 if i in [1,2] else 1,dilation=2 if i==3 else 1,groups=4 if i==4 else 1)
        if i==4:
            E[:,:,1:-1,1:-1]+=D
        D=normalize(E)
    saved[mode+"_filters"]=D
    # Compare low-frequency spatial energy and chromatic content of these static filters.
    smooth=gaussian_filter(D,sigma=(0,0,3,3))
    gray=D.mean(axis=1)
    energy=np.sum(D*D,axis=(1,2,3))
    spatial=np.sum(smooth*smooth,axis=(1,2,3))/energy
    chromatic=np.sum((D-D.mean(axis=1,keepdims=True))**2,axis=(1,2,3))/energy
    print(mode,"smoothed-energy fractions",spatial)
    print(mode,"chromatic-energy fractions",chromatic)
    if mode=="group_contrast":
        for u in [1,2,7,9,10,11]:
            T=zoom(smooth[u].mean(axis=0),(13/smooth.shape[2],13/smooth.shape[3]),order=1)
            T/=max(np.max(abs(T)),1e-12)
            print("unit",u,"coarse signed luminance of compound filter:\n",np.round(T,1))
np.savez("/work/spatial_weight_filters.npz",**saved)
