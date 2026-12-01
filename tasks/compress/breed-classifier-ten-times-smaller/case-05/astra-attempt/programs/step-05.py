# WHY: Build finite-grid convolution-operator Gram matrices and padding-aware bias/DC decompositions, without applying any operator to an image.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import lsq_linear

def ops(n, stride, offsets, average=(0,), count=None):
    if count is None: count=(n+stride-1)//stride
    O=np.zeros((len(offsets),count,n))
    for a,k in enumerate(offsets):
        for t in range(count):
            for d in average:
                j=stride*t+k+d
                if 0<=j<n: O[a,t,j]+=1/len(average)
    return O

def covariance(n, natural=False):
    d=np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])
    if natural:
        return .1*np.exp(-d/1.2)+.9*np.exp(-d/8)+1e-5*np.eye(n)
    return .35+.65*np.exp(-d/2)+1e-5*np.eye(n)

def gram(A,B,C,global_weight=.25):
    G=np.einsum('aoi,ij,boj->ab',A,C,B,optimize=True)/A.shape[1]
    G+=global_weight*(A.mean(1)@C@B.mean(1).T)
    return G

def axis_pair(n,stride,src_offsets,tgt_offsets,src_average=(0,),tgt_average=(0,),natural=False,global_weight=.25):
    O=ops(n,stride,src_offsets,src_average)
    P=ops(n,stride,tgt_offsets,tgt_average)
    C=covariance(n,natural)
    Gs=gram(O,O,C,global_weight)
    Gt=gram(P,P,C,global_weight)
    Gts=gram(P,O,C,global_weight)
    ds=O.sum(2).mean(1); dt=P.sum(2).mean(1)
    Q=np.linalg.solve(Gt,Gts)
    v=np.linalg.solve(Gt,dt)
    Q+=np.outer(v/(dt@v),ds-dt@Q)
    return dict(Q=Q,Gs=Gs,Gt=Gt,ds=ds,dt=dt)

def pair2(y,x):
    return {k:np.kron(y[k],x[k]) for k in ('Q','Gs','Gt','ds','dt')}

def full4(a):
    out=np.zeros((96,96,3,3))
    for g in range(4):
        out[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return out

def setups():
    S={}
    S[1]=pair2(axis_pair(64,2,[-1,0,1],[-2,0,2],tgt_average=(0,1),natural=True),
               axis_pair(64,2,[-2,-1,0,1,2],[-2,0,2],tgt_average=(0,1),natural=True))
    S[2]=pair2(axis_pair(32,2,[-2,-1,0,1,2],[-1,0,1]),
               axis_pair(32,2,[-1,0,1],[-1,0,1]))
    S[3]=pair2(axis_pair(16,1,[-2,0,2],[-1,0,1]),
               axis_pair(16,1,[-2,0,2],[-1,0,1]))
    S[4]=pair2(axis_pair(16,2,[-2,0,2],[-1,0,1],src_average=(0,1)),
               axis_pair(16,2,[-2,0,2],[-1,0,1],src_average=(0,1)))
    # Reference norm for layer 4 uses the original post-pooling spatial grid.
    R4=pair2(axis_pair(8,1,[-1,0,1],[-1,0,1]),
              axis_pair(8,1,[-1,0,1],[-1,0,1]))
    S[4]['Gref']=R4['Gs']
    S[5]=pair2(axis_pair(8,1,[0],[-1,0,1],global_weight=.5),
               axis_pair(8,1,[-3,-2,-1,0,1,2,3],[-1,0,1],global_weight=.5))
    S[6]=pair2(axis_pair(8,2,[-3,-2,-1,0,1,2,3],[-1,0,1],src_average=(0,1),global_weight=.5),
               axis_pair(8,2,[0],[-1,0,1],src_average=(0,1),global_weight=.5))
    R6=pair2(axis_pair(8,1,[-3,-2,-1,0,1,2,3],[-1,0,1],global_weight=.5),
              axis_pair(8,1,[0],[-1,0,1],global_weight=.5))
    S[6]['Gref']=R6['Gs']
    return S

def infer_centers(W,S,ridge=.3):
    centers={}; offsets={}; priors={}
    for l in range(2,7):
        a=W[f'conv{l}_w']
        if l==4: a=full4(a)
        a=a.reshape(a.shape[0],a.shape[1],-1)
        A=a@S[l]['ds']
        b=W[f'conv{l}_b']; z=A.sum(1)
        mu0,beta0=np.linalg.lstsq(np.stack([-z,np.ones_like(z)],1),b,rcond=None)[0]
        lam=ridge*np.mean(np.sum(A*A,axis=0))
        M=np.concatenate([A,np.sqrt(lam)*np.eye(A.shape[1])],axis=0)
        y=np.r_[-b+beta0,np.full(A.shape[1],mu0*np.sqrt(lam))]
        mu=lsq_linear(M,y,bounds=(max(.02,mu0*.25),mu0*2),tol=1e-12).x
        centers[l-1]=mu
        offsets[l]=b+A@mu
        priors[l-1]=mu0
    return centers,offsets,priors
'''
Path('/work/weight_design.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from weight_design import *
W=np.load('/work/source_weights.npz')
S=setups()
centers,offsets,priors=infer_centers(W,S)
for l in range(1,7):
    q=S[l]
    error=np.max(np.abs(q['dt']@q['Q']-q['ds']))
    print('layer',l,'projection',q['Q'].shape,'mean-DC constraint error',error)
    if l>1:
        print(' input-center quantiles',np.round(np.percentile(centers[l-1],[0,10,50,90,100]),4),
              'bias-equation residual mean/std',np.round([offsets[l].mean(),offsets[l].std()],4))
np.savez('/work/padding_aware_centers.npz',
         **{f'c{i}':v for i,v in centers.items()},
         **{f'offset{i}':v for i,v in offsets.items()},
         **{f'prior{i}':np.array(v) for i,v in priors.items()})
