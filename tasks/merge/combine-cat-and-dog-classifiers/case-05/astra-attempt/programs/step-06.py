# WHY: Implement positive channel folding and build shared early layers using weight-only clustering.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

def root(K, floor=1e-10):
    e,V=eigh((K+K.T)*.5)
    return (V*np.sqrt(np.maximum(e,floor)))@V.T

def spatial(h,w,ell,independent=0.1):
    p=np.stack(np.meshgrid(np.arange(h),np.arange(w),indexing="ij"),-1).reshape(-1,2)
    R=np.exp(-((p[:,None]-p[None,:])**2).sum(2)/(2*ell**2))
    return independent*np.eye(h*w)+(1-independent)*R

def descriptor(T,b,Kc,Ks):
    n,c,h,w=T.shape
    Z=np.einsum("oiq,ij,qr->ojr",T.reshape(n,c,h*w),root(Kc),root(Ks),optimize=True)
    return np.concatenate([Z.reshape(n,-1),b[:,None]],axis=1)

def spherical_fold(T,b,Z,k,importance):
    n=len(Z)
    scales=np.maximum(np.linalg.norm(Z,axis=1),1e-10)
    X=Z/scales[:,None]
    wt=np.maximum((scales*importance)**2,1e-10)
    wt/=wt.mean()
    sums=wt[:,None]*X
    groups=[[i] for i in range(n)]
    while len(groups)>k:
        norms=np.linalg.norm(sums,axis=1)
        merged=np.sqrt(np.maximum(norms[:,None]**2+norms[None,:]**2+2*sums@sums.T,0))
        cost=norms[:,None]+norms[None,:]-merged
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if j<i: i,j=j,i
        sums[i]+=sums[j]; groups[i]+=groups[j]
        sums=np.delete(sums,j,axis=0); groups.pop(j)
    labels=np.empty(n,dtype=int)
    for j,ids in enumerate(groups): labels[ids]=j
    for it in range(30):
        sums=np.array([(wt[labels==j,None]*X[labels==j]).sum(0) for j in range(k)])
        centers=sums/np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-12)
        similarities=X@centers.T
        new=similarities.argmax(1)
        # Keep each center represented, rather than silently dropping width.
        for j in range(k):
            if not np.any(new==j):
                old=np.where(labels==j)[0]
                if len(old): new[old[np.argmax(wt[old])]]=j
        if np.array_equal(new,labels): break
        labels=new
    M=np.zeros((k,n)); U=np.zeros((n,k))
    for j in range(k):
        ids=np.where(labels==j)[0]
        S=(wt[ids,None]*X[ids]).sum(0)
        M[j,ids]=wt[ids]/(scales[ids]*max(np.linalg.norm(S),1e-12))
        U[ids,j]=scales[ids]
    outT=(M@T.reshape(n,-1)).reshape((k,)+T.shape[1:])
    outb=M@b
    outZ=M@Z
    cos=np.sum(X*outZ[labels],axis=1)
    print("fold",n,"->",k,"weighted cosine",np.average(cos,weights=wt),
          "cos quantiles",np.round(np.quantile(cos,[0,.1,.25,.5,.75,1]),3),
          "sizes",np.bincount(np.bincount(labels,minlength=k)).tolist())
    return outT,outb,U,outZ,labels

def fold_input(T,U):
    return np.einsum("oihw,ij->ojhw",T,U,optimize=True)

def block_conv(A,B):
    o,i,h,w=A.shape
    C=np.zeros((2*o,2*i,h,w))
    C[:o,:i]=A; C[o:,i:]=B
    return C

def block_mat(A,B):
    o,i=A.shape
    C=np.zeros((2*o,2*i))
    C[:o,:i]=A; C[o:,i:]=B
    return C

def normcorr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-20))
    return G/d[:,None]/d[None,:]

def psd(K):
    e,V=eigh((K+K.T)*.5)
    return (V*np.maximum(e,0))@V.T

def medoids(G,k,importance):
    # Greedy weighted facility-location criterion: squared positive coefficient similarity.
    d=np.maximum(np.diag(G),1e-14)
    C=np.maximum(normcorr(G),0)
    cost=(importance**2*d)[:,None]*(1-C**2)
    zero=importance**2*d
    best=zero.copy(); selected=[]
    for it in range(k):
        gains=np.maximum(best[:,None]-cost,0).sum(0)
        gains[selected]=-np.inf
        j=int(np.argmax(gains))
        selected.append(j)
        best=np.minimum(best,cost[:,j])
    # Discrete coordinate descent, scored only by parameter-descriptor errors.
    for it in range(5):
        changed=0
        for a in range(k):
            others=selected[:a]+selected[a+1:]
            base=np.minimum(zero,np.min(cost[:,others],axis=1))
            gains=np.maximum(base[:,None]-cost,0).sum(0)
            gains[others]=-np.inf
            j=int(np.argmax(gains))
            changed+=j!=selected[a]; selected[a]=j
        if not changed: break
    S=np.sort(selected)
    err=np.minimum(zero,np.min(cost[:,S],axis=1)).sum()/zero.sum()
    print("medoid parameter loss",err,"selected A/B",sum(S< len(G)//2),sum(S>=len(G)//2))
    return S

def positive_fold(G,S,max_support=5,conserve_norm=True):
    # Sparse nonnegative approximation of parameter descriptors, not of network outputs.
    n=len(G); k=len(S)
    d=np.sqrt(np.maximum(np.diag(G),1e-20))
    C=normcorr(G)
    Q=np.zeros((n,k))
    lookup={s:j for j,s in enumerate(S)}
    for i in range(n):
        if i in lookup:
            Q[i,lookup[i]]=1
            continue
        ids=[]; co=np.zeros(0)
        g=C[i,S]
        for t in range(max_support):
            rem=g.copy()
            if ids: rem-=C[np.ix_(S,S[ids])]@co
            rem[ids]=-np.inf
            j=int(np.argmax(rem))
            if rem[j]<.03: break
            ids.append(j)
            sub=C[np.ix_(S[ids],S[ids])]
            R=root(sub,1e-8)
            target=np.linalg.solve(R,g[ids])
            co=nnls(R,target,maxiter=1000)[0]
        if ids:
            if conserve_norm and co.sum()>0:
                co/=max(co.sum(),1.)
            Q[i,ids]=co*d[i]/d[S[ids]]
    return Q
'''
Path('/work/merge_utils.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from merge_utils import *
D=np.load('/work/sources.npz')
out={}
T=np.concatenate([D[s+'_c1_W'] for s in 'AB'])
b=np.concatenate([D[s+'_c1_b'] for s in 'AB'])
Kc=.2*np.eye(3)+.8*np.ones((3,3))
Ks=.05*np.eye(35)+.30*spatial(5,7,1,0)+.65*spatial(5,7,3,0)
Z=descriptor(T,b,Kc,Ks)
imp=np.concatenate([np.sqrt((D[s+'_c2_W']**2).sum((0,2,3))) for s in 'AB'])
out['c1_W'],out['c1_b'],U1,Z1,L1=spherical_fold(T,b,Z,48,imp)
K1=.5*np.eye(48)+.25*(Z1@Z1.T)+.25*np.ones((48,48))
T=fold_input(block_conv(D['A_c2_W'],D['B_c2_W']),U1)
b=np.concatenate([D[s+'_c2_b'] for s in 'AB'])
Z=descriptor(T,b,K1,spatial(3,3,1,.25))
imp=np.concatenate([np.sqrt((D[s+'_c3_W']**2).sum((0,2,3))) for s in 'AB'])
out['c2_W'],out['c2_b'],U2,Z2,L2=spherical_fold(T,b,Z,48,imp)
K2=.5*np.eye(48)+.25*(Z2@Z2.T)+.25*np.ones((48,48))
np.savez('/work/early.npz',**out,U1=U1,U2=U2,K1=K1,K2=K2,L1=L1,L2=L2)
print('first-layer mixed clusters',sum(len(set(np.where(L1==j)[0]//48))==2 for j in range(48)))
print('second-layer mixed clusters',sum(len(set(np.where(L2==j)[0]//48))==2 for j in range(48)))
