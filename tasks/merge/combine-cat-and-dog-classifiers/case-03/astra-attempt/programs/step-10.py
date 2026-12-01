# WHY: Build a second design with inhibitor-aware weight geometry and sparse weight-to-weight interpolation, without using logits as targets.
from pathlib import Path
src=Path('/work/foldlib.py').read_text()
src=src.replace('def geometry(w,b,C=None,R=None):','def geometry_original(w,b,C=None,R=None):',1)
pos=src.index('def cone_metric')
extra=r'''
def geometry(w,b,C=None,R=None):
    n,cin,h,ww=w.shape
    if C is None:C=np.eye(cin)
    if R is None:R=np.eye(h*ww)
    lc=np.linalg.cholesky(C+1e-9*np.eye(cin))
    lr=np.linalg.cholesky(R+1e-9*np.eye(h*ww))
    f=np.einsum('ncs,cd,st->ndt',w.reshape(n,cin,-1),lc,lr,optimize=True).reshape(n,-1)
    if cin!=3:
        ec,uc=np.linalg.eigh(C);er,ur=np.linalg.eigh(R)
        vc=uc[:,-1];vs=ur[:,-1]
        if vc.sum()<0:vc=-vc
        if vs.sum()<0:vs=-vs
        vc=np.linalg.solve(lc,vc)*np.sqrt(max(ec[-1],0))
        vs=np.linalg.solve(lr,vs)*np.sqrt(max(er[-1],0))
        v=np.kron(vc,vs);v/=np.linalg.norm(v)
        d=f@v
        f=f-.8*np.minimum(d,0)[:,None]*v[None,:]
    return np.concatenate([f,b[:,None]],1)

def sparse_weight_map(F,Fnew,primary,nnear=4,ridge=.02):
    n=len(F);k=len(Fnew)
    scale=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/scale[:,None]
    norms=np.linalg.norm(Fnew,axis=1)
    Qnew=Fnew/np.maximum(norms[:,None],1e-10)
    sim=Q@Qnew.T
    P=np.zeros((n,k))
    for i in range(n):
        order=np.argsort(-sim[i])
        inds=[int(primary[i])]
        for j in order:
            if j not in inds and sim[i,j]>=sim[i,primary[i]]-.15:
                inds.append(int(j))
            if len(inds)==nnear:break
        V=Qnew[inds]
        A=V@V.T+ridge*np.eye(len(inds))
        z=V@Q[i];z[0]+=ridge
        best=None
        for mask in range(1,1<<len(inds)):
            ix=np.array([j for j in range(len(inds)) if mask>>j&1])
            aa=A[np.ix_(ix,ix)];zz=z[ix]
            K=np.block([[aa,np.ones((len(ix),1))],[np.ones((1,len(ix))),np.zeros((1,1))]])
            sol=np.linalg.solve(K,np.r_[zz,1])[:-1]
            if sol.min()<-1e-8:continue
            full=np.zeros(len(inds));full[ix]=sol
            loss=full@A@full-2*z@full
            if best is None or loss<best[0]:best=(loss,full)
        P[i,inds]=scale[i]*best[1]/np.maximum(norms[inds],1e-10)
    return P

'''
src=src[:pos]+extra+src[pos:]
start=src.index('def fold(w,b,imp,k,')
end=src.index('def input_map',start)
src=src[:start]+r'''
def fold(w,b,imp,k,C=None,R=None,labels=None):
    f=geometry(w,b,C,R)
    M,P,groups,cs=partition(f,imp,k,labels)
    wn=np.einsum('jo,oihw->jihw',M,w,optimize=True);bn=M@b
    norm=np.maximum(np.linalg.norm(geometry(wn,bn,C,R),axis=1),1e-10)
    wn/=norm[:,None,None,None];bn/=norm
    fn=geometry(wn,bn,C,R)
    # The first two layers have small, closely-spaced filter dictionaries.
    if k==48:
        P=sparse_weight_map(f,fn,P.argmax(1))
    recon=P@fn
    err=((f-recon)**2*imp[:,None]).sum()/(f*f*imp[:,None]).sum()
    print('fold',len(w),'->',k,'cos',np.round(np.quantile(cs,[0,.1,.25,.5,.75,1]),3),
          'weight error',round(float(err),5),
          'sizes',np.bincount([len(g) for g in groups]).tolist())
    return wn,bn,P,groups

'''+src[end:]
Path('/work/foldcone.py').write_text(src)
import sys,numpy as np
sys.path.insert(0,'/work')
import foldcone as F
S=np.load('/work/sources.npz')
E,I=F.build_early(S)
np.savez('/work/early_cone.npz',**E,**{'imp_'+k:v for k,v in I.items()})
D=F.build_rest(S,E,I,'/work/fold_cone.npz')
