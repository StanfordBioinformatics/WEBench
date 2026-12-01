# WHY: Compute spatial-frequency and extent descriptors directly from convolution
# kernels, then align them with weight-derived class directions.
import numpy as np
A=np.load("/work/weights_copy.npz")
D=A["fc2_w"]-A["fc2_w"].mean(0)
R=D@A["fc1_w"]
directions={}
for l in [6,5,4,3,2,1]:
    directions[l]=R.copy()
    if l==1: break
    M=A[f"conv{l}_w"].sum((2,3))
    if l==4:
        B=np.eye(96)
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]+=M[g*24:(g+1)*24]
        M=B
    R=R@M
save={}
for l in [1,2,3,4,5,6]:
    K=A[f"conv{l}_w"]
    e=(K*K).sum((1,2,3))
    kh,kw=K.shape[-2:]
    yy=np.arange(kh)-(kh-1)/2
    xx=np.arange(kw)-(kw-1)/2
    p=(K*K).sum(1)
    dc=(K.sum((2,3))**2).sum(1)/e
    ey=(p*yy[None,:,None]**2).sum((1,2))/e
    ex=(p*xx[None,None,:]**2).sum((1,2))/e
    cy=(p*yy[None,:,None]).sum((1,2))/e
    cx=(p*xx[None,None,:]).sum((1,2))/e
    if kh>1:
        corr_y=(K[:,:,1:,:]*K[:,:,:-1,:]).sum((1,2,3))/e
    else: corr_y=ey
    if kw>1:
        corr_x=(K[:,:,:,1:]*K[:,:,:,:-1]).sum((1,2,3))/e
    else: corr_x=ex
    F=np.stack([np.log(e),dc,ey,ex,cy,cx,corr_y,corr_x],axis=1)
    F=(F-F.mean(0))/np.maximum(F.std(0),1e-12)
    C=directions[l].copy()
    C-=C.mean(1,keepdims=True)
    P=C@F
    P=(P-P.mean(0))/np.maximum(P.std(0),1e-12)
    save[f"layer{l}"]=P
    print("\nLAYER",l,"columns norm, DCpower, Yextent, Xextent, Ycenter, Xcenter, Ysmooth, Xsmooth")
    print(np.round(P,2))
np.savez("/work/kernel_traits.npz",**save)
