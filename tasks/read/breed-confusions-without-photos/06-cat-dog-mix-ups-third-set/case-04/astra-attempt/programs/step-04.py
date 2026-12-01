# WHY: Construct spatial class templates solely by reverse weight products, to inspect learned spatial/color structure.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def transpose(D,K,Hin,Win,stride=1,pad=(0,0),dil=1,groups=1):
    n,co,ho,wo=D.shape
    _,ci,kh,kw=K.shape
    X=np.zeros((n,ci*groups,Hin,Win))
    for g in range(groups):
        outs=slice(g*co//groups,(g+1)*co//groups)
        ins=slice(g*ci,(g+1)*ci)
        for iy in range(kh):
            yy=np.arange(ho)*stride+iy*dil-pad[0]
            oy=np.where((yy>=0)&(yy<Hin))[0]
            for ix in range(kw):
                xx=np.arange(wo)*stride+ix*dil-pad[1]
                ox=np.where((xx>=0)&(xx<Win))[0]
                Z=np.einsum("oc,noyx->ncyx",K[outs,:,iy,ix],D[:,outs][:,:,oy][:,:,:,ox],optimize=True)
                for a,y in enumerate(yy[oy]):
                    X[:,ins,y,xx[ox]] += Z[:,:,a,:]
    return X
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
head=F@np.asarray(W["fc1_w"])
saved={}
chars=" .:-=+*#%@"
for mode in ["linear","guidedcentered"]:
    D=np.zeros((8,128,8,8))
    D[:,:,3:5,3:5]=head[:,:,None,None]/4
    for i in [6,5,4,3,2,1]:
        if mode=="guidedcentered":
            D=np.maximum(D,0)
            D-=D.mean(0,keepdims=True)
        K=np.asarray(W[f"conv{i}_w"])
        if i==6: D=transpose(D,K,8,8,pad=(3,0))
        if i==5: D=transpose(D,K,8,8,pad=(0,3))
        if i==4: D=D+transpose(D,K,8,8,pad=(1,1),groups=4)
        if i==3:
            D=np.repeat(np.repeat(D,2,2),2,3)/4
            D=transpose(D,K,16,16,pad=(2,2),dil=2)
        if i==2: D=transpose(D,K,32,32,stride=2,pad=(2,1))
        if i==1: D=transpose(D,K,64,64,stride=2,pad=(1,2))
    saved[mode]=D
    print("\n",mode)
    for u in range(8):
        M=gaussian_filter(D[u].mean(0),2).reshape(16,4,16,4).mean((1,3))
        M=M-M.mean()
        scale=max(np.max(abs(M)),1e-12)
        idx=np.clip(((M/scale+1)*4.5).astype(int),0,9)
        print("UNIT",u,"RGB total",D[u].sum((1,2)),"lum range",M.min(),M.max())
        print("\n".join("".join(chars[i] for i in row) for row in idx))
np.savez("/work/spatial_weight_templates.npz",**saved)
