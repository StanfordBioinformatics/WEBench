
import numpy as np
def transpose_kernel(V,K,shape,stride=1,padding=(0,0),dilation=1,groups=1):
    n,co,ho,wo=V.shape
    ci=K.shape[1]*groups
    hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    for g in range(groups):
        v=V[:,g*(co//groups):(g+1)*(co//groups)]
        k=K[g*(co//groups):(g+1)*(co//groups)]
        for a in range(K.shape[2]):
            yy=np.arange(ho)*stride-padding[0]+a*dilation
            oy=np.flatnonzero((yy>=0)&(yy<hi))
            for b in range(K.shape[3]):
                xx=np.arange(wo)*stride-padding[1]+b*dilation
                ox=np.flatnonzero((xx>=0)&(xx<wi))
                if len(oy)==0 or len(ox)==0: continue
                prod=np.einsum("noyx,oi->niyx",v[:,:,oy[:,None],ox],k[:,:,a,b],optimize=True)
                out[:,g*(ci//groups):(g+1)*(ci//groups),yy[oy,None],xx[ox]]+=prod
    return out
def templates(W,mode="signed",spatial="center"):
    A=W["fc2_w"].copy()
    A-=A.mean(0)
    if mode=="clip": A=np.maximum(A,0)
    A=A@W["fc1_w"]
    if mode=="clip": A=np.maximum(A,0)
    V=np.zeros((12,128,8,8))
    if spatial=="center":V[:,:,3:5,3:5]=A[:,:,None,None]/4
    else:V[:]=A[:,:,None,None]/64
    history={}
    for l,shape,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),
        (5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),
        (3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),
        (1,(64,64),2,(1,2),1,1)]:
        if l==3: V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)/4
        T=transpose_kernel(V,W[f"conv{l}_w"],shape,stride,pad,dil,groups)
        if l==4:T+=V
        V=T
        if mode=="clip" and l>1:V=np.maximum(V,0)
        V/=max(np.linalg.norm(V),1e-30)
        history[l]=V.copy()
    return V,history
