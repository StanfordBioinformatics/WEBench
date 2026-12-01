# WHY: Contract weight tensors backward into spatial coefficient maps, retaining convolution offsets; no image or forward activation is computed.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=W['fc2_w']-W['fc2_w'].mean(0)
F=W['conv1_w']
dc=F.sum((2,3))
lum=F.sum(1)
texture=np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2))
def adjoint_coeff(X,K,size,stride=1,pad=(0,0),dilation=1,groups=1):
    n,oc,ho,wo=X.shape
    _,icg,kh,kw=K.shape
    ic=icg*groups; ocg=oc//groups
    Y=np.zeros((n,ic,size[0],size[1]),dtype=np.float64)
    for r in range(kh):
        yi=np.arange(ho)*stride-pad[0]+r*dilation
        oy=np.flatnonzero((yi>=0)&(yi<size[0])); iy=yi[oy]
        for c in range(kw):
            xi=np.arange(wo)*stride-pad[1]+c*dilation
            ox=np.flatnonzero((xi>=0)&(xi<size[1])); ix=xi[ox]
            for group in range(groups):
                sl=slice(group*ocg,(group+1)*ocg)
                sub=X[:,sl][:,:,oy][:,:,:,ox]
                z=np.einsum('oi,nohw->nihw',K[sl,:,r,c],sub,optimize=True)
                for a,b in enumerate(iy):
                    Y[:,group*icg:(group+1)*icg,b,ix]+=z[:,:,a,:]
    return Y
def coarse(X,k=8):
    h,w=X.shape[-2:]
    return X.reshape(*X.shape[:-2],k,h//k,k,w//k).mean(axis=(-3,-1))
allmaps={}
for gate in [False,True]:
    C=A@W['fc1_w']
    X=np.broadcast_to(C[:,:,None,None]/64,(8,128,8,8)).copy()
    for l,size,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),(3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),(1,(64,64),2,(1,2),1,1)]:
        if l==3:
            X=np.repeat(np.repeat(X,2,axis=2),2,axis=3)/4
        if gate:
            b=W[f'conv{l}_b']
            X=X*expit(b/np.std(b))[None,:,None,None]
        old=X
        X=adjoint_coeff(X,W[f'conv{l}_w'],size,stride,pad,dil,groups)
        if l==4:X+=old
        if l==2:
            allmaps[f'conv1_coeff_gate{gate}']=X
            T=np.einsum('nchw,c->nhw',X,texture)
            R=np.einsum('nchw,c->nhw',X,dc@np.array([1,0,-1]))
            L=np.einsum('nchw,c->nhw',X,dc.sum(1))
            for u in range(8):
                print("gate",gate,"unit",u,"texture spatial coefficient\n",coarse(T[u],4))
                print("red-blue\n",coarse(R[u],4),"luminance\n",coarse(L[u],4))
    allmaps[f'input_coeff_gate{gate}']=X
np.savez('/work/spatial_weight_coefficients.npz',**allmaps)
