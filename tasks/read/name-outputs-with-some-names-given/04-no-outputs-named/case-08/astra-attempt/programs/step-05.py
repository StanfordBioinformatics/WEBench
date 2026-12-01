# WHY: Form spatial coefficient diagrams using only transposed weight contractions.
# No input, forward activation, activation mask, or model evaluation is used.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def transpose_kernel(C,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,oc,oh,ow=C.shape
    _,icg,kh,kw=K.shape
    ih,iw=shape
    R=np.zeros((n,icg*groups,ih,iw))
    ocg=oc//groups
    for a in range(kh):
        yy=np.arange(oh)*stride-pad[0]+a*dilation
        oy=np.where((yy>=0)&(yy<ih))[0]; iy=yy[oy]
        for b in range(kw):
            xx=np.arange(ow)*stride-pad[1]+b*dilation
            ox=np.where((xx>=0)&(xx<iw))[0]; ix=xx[ox]
            for g in range(groups):
                c=C[:,g*ocg:(g+1)*ocg][:,:,oy][:,:,:,ox]
                r=np.einsum("nohw,oi->nihw",c,K[g*ocg:(g+1)*ocg,:,a,b],optimize=True)
                R[:,g*icg:(g+1)*icg,iy[:,None],ix[None,:]]+=r
    return R

A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
results={}
for mode in ["linear","positive","positive_norm"]:
    def prep(C):
        if mode!="linear": C=np.maximum(C,0)
        return C/np.maximum(np.linalg.norm(C.reshape(12,-1),axis=1).reshape((12,)+(1,)*(C.ndim-1)),1e-15)
    def kernel(i):
        K=np.array(W[f"conv{i}_w"])
        if mode=="positive_norm":
            K/=np.linalg.norm(K.reshape(K.shape[0],-1),axis=1)[:,None,None,None]
        return K
    C=prep(A)@np.asarray(W["fc1_w"])
    C=prep(C)
    # A central spatial coefficient, independent of any image or activation.
    D=np.zeros((12,128,8,8))
    D[:,:,3:5,3:5]=C[:,:,None,None]/4
    D=transpose_kernel(prep(D),kernel(6),(8,8),pad=(3,0))
    D=transpose_kernel(prep(D),kernel(5),(8,8),pad=(0,3))
    D=prep(D)
    D=D+transpose_kernel(D,kernel(4),(8,8),pad=(1,1),groups=4)
    D=np.repeat(np.repeat(prep(D),2,axis=2),2,axis=3)/4
    D=transpose_kernel(D,kernel(3),(16,16),pad=(2,2),dilation=2)
    D=transpose_kernel(prep(D),kernel(2),(32,32),stride=2,pad=(2,1))
    results[mode+"_conv1_coeff"]=D
    D=transpose_kernel(prep(D),kernel(1),(64,64),stride=2,pad=(1,2))
    results[mode]=D
    sm=gaussian_filter(D,sigma=(0,0,3,3))
    pooled=sm.reshape(12,3,8,8,8,8).mean(axis=(3,5))
    print("\nMODE",mode)
    # Broad spatial summaries of the diagrams.
    for u in range(12):
        center=sm[u,:,16:48,16:48].mean(axis=(1,2))
        whole=sm[u].mean(axis=(1,2))
        print(u,"whole RGB",whole*1e3,"center RGB",center*1e3)
np.savez("/work/spatial_coefficients.npz",**results)
# Persist the purely algebraic transpose helper for further coefficient analysis.
import inspect
