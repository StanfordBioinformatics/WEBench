# WHY: Apply nonnegative projections to backward weight-coefficient maps to summarize excitatory feature structure, without evaluating the source network.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc2_w']-W['fc2_w'].mean(0)
def adj(X,K,size,stride=1,pad=(0,0),dilation=1,groups=1):
    n,oc,ho,wo=X.shape; _,icg,kh,kw=K.shape
    ocg=oc//groups
    Y=np.zeros((n,icg*groups,*size))
    for r in range(kh):
        yy=np.arange(ho)*stride-pad[0]+r*dilation
        oy=np.flatnonzero((yy>=0)&(yy<size[0])); iy=yy[oy]
        for c in range(kw):
            xx=np.arange(wo)*stride-pad[1]+c*dilation
            ox=np.flatnonzero((xx>=0)&(xx<size[1])); ix=xx[ox]
            for g in range(groups):
                s=slice(g*ocg,(g+1)*ocg)
                Z=np.einsum('oi,nohw->nihw',K[s,:,r,c],X[:,s][:,:,oy][:,:,:,ox],optimize=True)
                for a,b in enumerate(iy):Y[:,g*icg:(g+1)*icg,b,ix]+=Z[:,:,a,:]
    return Y
F=W['conv1_w']; dc=F.sum((2,3)); lum=F.sum(1)
descr=np.column_stack([dc.sum(1),dc@np.array([1,0,-1]),dc@np.array([-1,2,-1]),
    np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2)),
    np.linalg.norm(np.diff(lum,axis=1),axis=(1,2)),
    np.linalg.norm(np.diff(lum,axis=2),axis=(1,2))])
cache={}
for start in ['signed','positive']:
  for normed in [False,True]:
    B=W['fc1_w']
    if normed:B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=(A if start=='signed' else np.maximum(A,0))@B
    C=np.maximum(C,0)
    X=np.zeros((8,128,8,8))
    X[:,:,3:5,3:5]=C[:,:,None,None]/4
    for l,size,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4),(3,(16,16),1,(2,2),2,1),
        (2,(32,32),2,(2,1),1,1),(1,(64,64),2,(1,2),1,1)]:
        if l==3:X=np.repeat(np.repeat(X,2,axis=2),2,axis=3)/4
        k=W[f'conv{l}_w']
        if normed:k=k/np.linalg.norm(k.reshape(k.shape[0],-1),axis=1)[:,None,None,None]
        old=X
        X=adj(X,k,size,stride,pad,dil,groups)
        if l==4:X+=old
        if l>1:X=np.maximum(X,0)
        if l==2:
            c=X.sum((2,3)); c=c/np.linalg.norm(c,axis=1,keepdims=True)
            print(start,"normed",normed,"centered channel descriptor\n",(c-c.mean(0))@descr)
            print("conv1 coefficient cosine\n",c@c.T)
            print("largest coefficient channels",np.argsort(c,axis=1)[:,-8:][:,::-1])
            cache[f'coeff_{start}_{normed}']=X
    cache[f'input_{start}_{normed}']=X
    color=X.sum((2,3)); color-=color.mean(0)
    print("RGB coefficient sums\n",color)
np.savez('/work/projected_weight_coefficients.npz',**cache)
