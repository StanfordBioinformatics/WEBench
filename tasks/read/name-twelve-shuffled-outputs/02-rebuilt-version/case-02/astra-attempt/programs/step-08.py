# WHY: Inspect centered, signed weight-path templates and pairwise differences.
# This composes weight operators only; it does not run the classifier.
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path
code=r'''
import numpy as np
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
def spatial_paths(rect=False,gate=0,center=True):
    D=A["fc2_w"]-A["fc2_w"].mean(0)
    if rect: D=np.maximum(D,0)
    D=D@A["fc1_w"]
    if center:
        R=np.zeros((12,128,8,8))
        R[:,:,3:5,3:5]=D[:,:,None,None]/4
    else:
        R=np.broadcast_to(D[:,:,None,None]/64,(12,128,8,8)).copy()
    stages={}
    for l,shape,stride,pad,dil,grp in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),(3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),(1,(64,64),2,(1,2),1,1)]:
        if l==3: R=R.repeat(2,2).repeat(2,3)/4
        if rect: R=np.maximum(R,0)
        if gate:
            # A deterministic bias-derived diagonal weighting, not measured gates.
            b=A[f"conv{l}_b"]
            z=(b-np.median(b))/max(b.std(),1e-12)
            s=1/(1+np.exp(-gate*z))
            R=R*s[None,:,None,None]
        stages[l]=R.copy()
        old=R
        R=trans(R,A[f"conv{l}_w"],shape,stride,pad,dil,grp)
        if l==4: R+=old
    return R,stages
'''
Path("/work/weight_paths.py").write_text(code)
exec(code)
saved={}
chars=" .:-=+*#%@"
def show(Z):
    Z=Z/max(np.max(np.abs(Z)),1e-12)
    for row in Z:
        print("".join(chars[int(np.clip((v+1)*4.499,0,9))] for v in row))
for gate in [0,0.5,-0.5]:
    R,stages=spatial_paths(False,gate,True)
    saved[f"gate{gate}"]=R
    sm=gaussian_filter(R,(0,0,4,4))
    sm=sm.reshape(12,3,16,4,16,4).mean((3,5))
    print("\nBIAS WEIGHTING",gate,"RGB sums")
    print(np.round(R.sum((2,3)),2))
    if gate==0:
        for u in range(12):
            print("UNIT",u,"luminance")
            show(sm[u].sum(0))
        for a,b in [(5,10),(8,9),(6,7)]:
            print("DIFFERENCE",a,"minus",b,"luminance")
            show((sm[a]-sm[b]).sum(0))
            print("DIFFERENCE",a,"minus",b,"red-blue")
            show((sm[a]-sm[b])[0]-(sm[a]-sm[b])[2])
np.savez("/work/centered_paths.npz",**saved)
