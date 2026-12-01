# WHY: Implement weight-only channel folding and construct the shared early layers using tensor geometry.
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import block_diag

def spatial_metric(h,w,length=1.0):
    xy=np.array([(i,j) for i in range(h) for j in range(w)])
    d=np.sqrt(((xy[:,None]-xy[None,:])**2).sum(2))
    return .05*np.eye(h*w)+.95*np.exp(-d/length)

def geometry(w,b,C=None,R=None):
    n,cin,h,ww=w.shape
    if C is None: C=np.eye(cin)
    if R is None: R=np.eye(h*ww)
    lc=np.linalg.cholesky(C+1e-9*np.eye(cin))
    lr=np.linalg.cholesky(R+1e-9*np.eye(h*ww))
    f=np.einsum('ncs,cd,st->ndt',w.reshape(n,cin,-1),lc,lr,optimize=True)
    return np.concatenate([f.reshape(n,-1),b[:,None]],1)

def cone_metric(f, ridge=.15):
    n=np.linalg.norm(f,axis=1)
    c=(f@f.T)/np.maximum(n[:,None]*n[None,:],1e-15)
    c=np.clip(c,-1,1)
    # A positive-semidefinite polynomial metric on weight directions.
    return (1-ridge)*((1+c)/2)**2+ridge*np.eye(len(c))

def partition(F, importance, k, labels=None):
    n=len(F)
    m=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/m[:,None]
    s=np.maximum(importance*m*m,1e-12)
    V=Q*s[:,None]
    members=[[i] for i in range(n)]
    if labels is not None: labels=list(labels)
    while len(V)>k:
        gram=V@V.T
        lens=np.sqrt(np.maximum(np.diag(gram),0))
        newlen=np.sqrt(np.maximum(lens[:,None]**2+lens[None,:]**2+2*gram,0))
        cost=lens[:,None]+lens[None,:]-newlen
        np.fill_diagonal(cost,np.inf)
        if labels is not None:
            cost[np.array(labels)[:,None]!=np.array(labels)[None,:]]=np.inf
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j:i,j=j,i
        V[i]+=V[j];V=np.delete(V,j,0)
        members[i]+=members[j];del members[j]
        if labels is not None: del labels[j]
    P=np.zeros((n,k));M=np.zeros((k,n));cs=[]
    for j,g in enumerate(members):
        norm=np.linalg.norm((Q[g]*s[g,None]).sum(0))
        M[j,g]=s[g]/m[g]/max(norm,1e-15)
        P[g,j]=m[g]
        q=(Q[g]*s[g,None]).sum(0)/max(norm,1e-15)
        cs.extend((Q[g]@q).tolist())
    return M,P,members,np.array(cs)

def fold(w,b,imp,k,C=None,R=None,labels=None):
    f=geometry(w,b,C,R)
    M,P,groups,cs=partition(f,imp,k,labels)
    wn=np.einsum('jo,oihw->jihw',M,w,optimize=True)
    bn=M@b
    recon=P@geometry(wn,bn,C,R)
    err=((f-recon)**2*imp[:,None]).sum()/(f*f*imp[:,None]).sum()
    print('fold',len(w),'->',k,'cos quantiles',np.round(np.quantile(cs,[0,.1,.25,.5,.75,1]),3),
          'weighted relative error',round(float(err),5),
          'sizes',np.bincount([len(g) for g in groups]).tolist())
    return wn,bn,P,groups

def input_map(w,P):
    return np.einsum('oihw,ij->ojhw',w,P,optimize=True)

def importance(S,p):
    h=S[p+'_head_W']; h=h-h.mean(0)
    vf=(h*h).sum(0)
    vr=(S[p+'_fc_W']**2).T@vf
    vh=vr+np.einsum('oihw,o->i',S[p+'_c5_W']**2,vr)
    v3=vh*(S[p+'_c4_W']**2).sum((1,2,3))
    w4=S[p+'_c4_W'].reshape(128,-1)
    v3[(w4.max(1)<=0)&(S[p+'_c4_b']<=0)]=0
    v2=np.einsum('oihw,o->i',S[p+'_c3_W']**2,v3)
    v1=np.einsum('oihw,o->i',S[p+'_c2_W']**2,v2)
    return dict(c1=v1,c2=v2,c3=v3,h=vh,r=vr,fc=vf)

def blockconv(a,b):
    o,i,h,w=a.shape; p,j,_,_=b.shape
    out=np.zeros((o+p,i+j,h,w))
    out[:o,:i]=a;out[o:,i:]=b
    return out

def build_early(S):
    ia=importance(S,'A');ib=importance(S,'B')
    # Equal total source importance, so neither species consumes the capacity.
    for d in (ia,ib):
        scale=d['c1'].sum()
        for key in d:d[key]/=scale
    imp={k:np.r_[ia[k],ib[k]] for k in ia}
    C0=.5*np.eye(3)+.5*np.ones((3,3))
    R1=spatial_metric(5,7,1.5)
    w1,b1,P1,g1=fold(np.r_[S['A_c1_W'],S['B_c1_W']],
                     np.r_[S['A_c1_b'],S['B_c1_b']],imp['c1'],48,C0,R1)
    C1=cone_metric(geometry(w1,b1,C0,R1))
    w2old=input_map(blockconv(S['A_c2_W'],S['B_c2_W']),P1)
    b2old=np.r_[S['A_c2_b'],S['B_c2_b']]
    R2=spatial_metric(3,3,1.0)
    w2,b2,P2,g2=fold(w2old,b2old,imp['c2'],48,C1,R2)
    C2=cone_metric(geometry(w2,b2,C1,R2))
    w3=input_map(blockconv(S['A_c3_W'],S['B_c3_W']),P2)
    b3=np.r_[S['A_c3_b'],S['B_c3_b']]
    return dict(c1_W=w1,c1_b=b1,c2_W=w2,c2_b=b2,
                w3=w3,b3=b3,C2=C2,P1=P1,P2=P2),imp
'''
Path('/work/foldlib.py').write_text(code)
import sys,numpy as np
sys.path.insert(0,'/work')
from foldlib import *
S=np.load('/work/sources.npz')
E,I=build_early(S)
np.savez('/work/early.npz',**E,**{'imp_'+k:v for k,v in I.items()})
F3=geometry(E['w3'],E['b3'],E['C2'],spatial_metric(1,7,1.0))
n=np.linalg.norm(F3,axis=1)
c=F3@F3.T/(n[:,None]*n[None,:])
np.fill_diagonal(c,-2)
print("c3 best affine-weight cosine",np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3))
print("c1/c2 tensor norms",[(k,float(np.linalg.norm(E[k]))) for k in ['c1_W','c2_W']])
