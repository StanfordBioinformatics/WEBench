# WHY: Refine front-block parameter factorizations with sparse positive decoders
# and anchored least squares on weight tensors only.
import numpy as np, sys, shutil
from pathlib import Path
sys.path.insert(0,'/work')
shutil.copy('/work/answer.npz','/work/answer_v1.npz')
shutil.copy('/work/front.npz','/work/front_v1.npz')
code=r'''

def merge_refined(K,b,means,r,metric,importance=None,seeds=32,input_center=None):
    raw,bias,D,chan,st=merge(K,b,means,r,metric,importance,seeds,input_center)
    n=len(K); shape=K.shape[1:]
    center=np.zeros(K[0].size) if input_center is None else np.asarray(input_center).reshape(-1)
    A=np.c_[K.reshape(n,-1),b+K.reshape(n,-1)@center]/means[:,None]
    G=np.zeros((A.shape[1],A.shape[1])); G[:-1,:-1]=metric; G[-1,-1]=1
    root=psqrt(G); F=A@root
    P=np.c_[raw.reshape(r,-1),bias+raw.reshape(r,-1)@center]
    P0=P.copy()
    norm0=np.linalg.norm(P0@root,axis=1)
    importance=np.ones(n) if importance is None else importance
    wt=importance*means**2
    wt/=wt.mean()
    def decode(P):
        PF=P@root
        cos=F@PF.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(PF,axis=1)[None,:])
        Q=np.zeros((n,r))
        for i in range(n):
            ids=np.argsort(-cos[i])[:4]
            ids=ids[cos[i,ids]>=max(.35,.55*cos[i,ids[0]])]
            if not len(ids): ids=np.array([np.argmax(cos[i])])
            Q[i,ids]=nnls(PF[ids].T,F[i])[0]
        return Q
    Q=decode(P)
    for it in range(4):
        H=(Q.T*wt)@Q
        B=(Q.T*wt)@A
        ridge=.3*np.trace(H)/r
        Pnew=np.linalg.solve(H+ridge*np.eye(r),B+ridge*P0)
        P=.65*Pnew+.35*P
        P*= (norm0/np.maximum(np.linalg.norm(P@root,axis=1),1e-12))[:,None]
        Q=decode(P)
    err=np.sqrt(np.sum(wt[:,None]*((A-Q@P)@root)**2)/
                np.sum(wt[:,None]*(A@root)**2))
    cosine=np.sum((P@root)*(P0@root),axis=1)/(norm0**2)
    raw=P[:,:-1].reshape((r,)+shape)
    bias=P[:,-1]-raw.reshape(r,-1)@center
    PG=raw.reshape(r,-1)@metric@raw.reshape(r,-1).T
    R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-15))
    chan=(np.pi-1)*(.7*R+.3*R*R)+1e-5*np.eye(r)
    st=dict(relative_error=err,prototype_cosine=cosine)
    print('anchored merge',n,'to',r,'relative tensor error',round(err,4),
          'prototype cos',np.round(np.quantile(cosine,[0,.5,1]),3))
    return raw,bias,means[:,None]*Q,chan,st
'''
p=Path('/work/weight_design.py'); p.write_text(p.read_text()+code)
s=Path('/work/build_front.py').read_text().replace('=merge(', '=merge_refined(')
Path('/work/build_front.py').write_text(s)
exec(compile(s,'build_front.py','exec'))
exec(compile(Path('/work/build_late.py').read_text(),'build_late.py','exec'))
