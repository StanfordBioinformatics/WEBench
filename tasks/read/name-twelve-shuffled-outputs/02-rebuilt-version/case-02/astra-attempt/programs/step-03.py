# WHY: Compose transposed convolution weight operators into spatial class signatures.
# These are products of weights, not activations or outputs for an input image.
import numpy as np
from scipy.ndimage import gaussian_filter
A=np.load("/work/weights_copy.npz")
def trans(R,K,shape,stride=1,pad=(0,0),dil=1,groups=1):
    n,oc,oh,ow=R.shape
    ic=K.shape[1]*groups
    H,W=shape
    out=np.zeros((n,ic,H,W))
    for g in range(groups):
        og=slice(g*oc//groups,(g+1)*oc//groups)
        ig=slice(g*ic//groups,(g+1)*ic//groups)
        for y in range(K.shape[2]):
            yy=np.arange(oh)*stride-pad[0]+y*dil
            iy=np.where((yy>=0)&(yy<H))[0]
            for x in range(K.shape[3]):
                xx=np.arange(ow)*stride-pad[1]+x*dil
                ix=np.where((xx>=0)&(xx<W))[0]
                v=np.einsum("nohw,oi->nihw",R[:,og][:,:,iy][:,:,:,ix],K[og,:,y,x],optimize=True)
                out[:,ig,yy[iy,None],xx[ix][None,:]]+=v
    return out
def paths(rect=False,norm=False):
    D=A["fc2_w"]-A["fc2_w"].mean(0)
    if rect: D=np.maximum(D,0)
    M=A["fc1_w"].copy()
    if norm: M/=np.linalg.norm(M,axis=1,keepdims=True)
    R=D@M
    R=np.broadcast_to(R[:,:,None,None]/64,(12,128,8,8)).copy()
    allR={}
    for l,shape,stride,pad,dil,grp in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),(3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),(1,(64,64),2,(1,2),1,1)]:
        if l==3:
            R=R.repeat(2,2).repeat(2,3)/4
        if rect: R=np.maximum(R,0)
        K=A[f"conv{l}_w"].copy()
        if norm: K/=np.sqrt((K*K).sum((1,2,3),keepdims=True))
        old=R
        R=trans(R,K,shape,stride,pad,dil,grp)
        if l==4: R+=old
        allR[l]=R
    return R,allR
save={}
for rect in [False,True]:
    R,_=paths(rect,False)
    save[f"rect{rect}"]=R
    sm=gaussian_filter(R,sigma=(0,0,4,4))
    sm=sm.reshape(12,3,16,4,16,4).mean((3,5))
    print("\nMODE",rect)
    for u in range(12):
        z=sm[u].mean(0)
        z=z/np.maximum(np.max(np.abs(z)),1e-12)
        chars=" .:-=+*#%@"
        print("UNIT",u,"RGB",np.round(R[u].sum((1,2)),3))
        for row in z:
            print("".join(chars[int(np.clip((v+1)*4.499,0,9))] for v in row))
np.savez("/work/spatial_paths.npz",**save)
# Store this weight-operator implementation for later weight-only analyses.
import inspect
# Source is saved explicitly because inspect may not recover sandbox definitions.
