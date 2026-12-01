# WHY: Implement and inspect weight-only channel coalescence; no inputs or network activations are used.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import block_diag
D=np.load('/work/sources.npz')

def blockconv(a,b):
    z=np.zeros((a.shape[0]+b.shape[0],a.shape[1]+b.shape[1],*a.shape[2:]))
    z[:len(a),:a.shape[1]]=a
    z[len(a):,a.shape[1]:]=b
    return z

def combine_in(w,r):
    return np.einsum('oihw,ij->ojhw',w,r,optimize=True)

def combine_out(t,w):
    return np.einsum('jo,oihw->jihw',t,w,optimize=True)

def rownorm(w):
    return np.linalg.norm(w.reshape(len(w),-1),axis=1)

def learned_rows(w):
    f=w.reshape(len(w),-1)
    # Subtract the known PyTorch initialization energy, and negative DC drift.
    return np.maximum(np.sum(f*f,axis=1)-1/3-np.minimum(f.sum(1),0)**2/f.shape[1],0)

def coalesce(x,importance,k,groups=None,maxsize=6):
    # Agglomerative nonnegative rank-one approximation of rows in a stated weight metric.
    n=len(x); g=x@x.T; importance=np.maximum(importance,1e-10)
    wg=np.sqrt(importance[:,None]*importance[None,:])*g
    clusters=[[i] for i in range(n)]
    def fit(c):
        q=wg[np.ix_(c,c)]
        v,u=np.linalg.eigh(q)
        u=u[:,-1]
        if u.sum()<0:u=-u
        if np.min(u)<-1e-7: return np.inf,None
        return max(0.,np.trace(q)-v[-1]),u
    costs=[0.]*n
    while len(clusters)>k:
        best=None
        for i in range(len(clusters)):
            for j in range(i):
                c=clusters[i]+clusters[j]
                if len(c)>maxsize:continue
                if groups is not None and len(set(groups[c]))>1:continue
                loss,u=fit(c)
                delta=loss-costs[i]-costs[j]
                if best is None or delta<best[0]:
                    best=(delta,i,j,loss)
        if best is None or not np.isfinite(best[0]):
            raise RuntimeError('No admissible merge')
        _,i,j,loss=best
        clusters[j]+=clusters[i];costs[j]=loss
        del clusters[i];del costs[i]
    t=np.zeros((k,n)); r=np.zeros((n,k))
    for j,c in enumerate(clusters):
        loss,u=fit(c)
        a=u*np.sqrt(importance[c]);a/=a.sum()
        t[j,c]=a
        rep2=a@g[np.ix_(c,c)]@a
        r[c,j]=np.maximum(g[np.ix_(c,c)]@a/max(rep2,1e-20),0)
    err=np.sum(importance[:,None]*(x-r@t@x)**2)/np.sum(importance[:,None]*x*x)
    return t,r,clusters,err

def fc_select(p,k=32):
    f=D[p+'_fc_W'];b=D[p+'_fc_b'];h=D[p+'_head_W'].copy()
    hb=D[p+'_head_b'].copy()
    h-=h.mean(0,keepdims=True);hb-=hb.mean()
    # Learned row energy and class-discriminative outgoing norm.
    imp=learned_rows(f)*np.sum(h*h,axis=0)
    keep=np.sort(np.argsort(imp)[-k:])
    # Only fold a discarded row when its incoming weight ray is genuinely close.
    x=np.c_[f,b]
    norms=np.linalg.norm(x,axis=1)
    cs=x@x[keep].T/np.maximum(norms[:,None]*norms[keep],1e-12)
    r=np.zeros((len(f),k));r[keep,np.arange(k)]=1
    for i in range(len(f)):
        if i in keep:continue
        j=np.argmax(cs[i])
        if cs[i,j]>.55:
            r[i,j]=(x[i]@x[keep[j]])/(x[keep[j]]@x[keep[j]])
    return f[keep],b[keep],h@r,hb,keep,r

def front():
    w1=np.concatenate([D[p+'_c1_W'] for p in ('A','B')])
    b1=np.concatenate([D[p+'_c1_b'] for p in ('A','B')])
    w2=blockconv(D['A_c2_W'],D['B_c2_W'])
    b2=np.r_[D['A_c2_b'],D['B_c2_b']]
    w3=blockconv(D['A_c3_W'],D['B_c3_W'])
    b3=np.r_[D['A_c3_b'],D['B_c3_b']]
    smooth=gaussian_filter(w1,(0,0,1,1)).reshape(96,-1)
    # A spatially smoothed weight metric, with a small full-band safeguard.
    x1=np.c_[smooth, .18*w1.reshape(96,-1), b1]
    imp1=np.sum(w2*w2,axis=(0,2,3))
    t1,r1,cl1,e1=coalesce(x1,imp1,48,maxsize=5)
    a1=combine_out(t1,w1); ab1=t1@b1
    w2=combine_in(w2,r1)
    # A PSD channel metric built exclusively from first-layer weight Gram matrices.
    f=gaussian_filter(a1,(0,0,1,1)).reshape(48,-1)
    gram=f@f.T
    ng=np.sqrt(np.diag(gram))
    gram=.5*gram+.5*np.outer(ng,ng)
    ev,vec=np.linalg.eigh(gram)
    factor=vec*np.sqrt(np.maximum(ev,0))
    sm2=gaussian_filter(w2,(0,0,.65,.65))
    path=np.einsum('oihw,ij->ojhw',sm2,factor,optimize=True).reshape(96,-1)
    # Normalize metric components to equal total energy before mixing.
    raw=w2.reshape(96,-1)
    path*=np.linalg.norm(raw)/max(np.linalg.norm(path),1e-12)
    x2=np.c_[.8*path,.6*raw,b2]
    imp2=np.sum(w3*w3,axis=(0,2,3))
    t2,r2,cl2,e2=coalesce(x2,imp2,48,maxsize=6)
    a2=combine_out(t2,w2);ab2=t2@b2
    a3=combine_in(w3,r2)
    return dict(c1_W=a1,c1_b=ab1,c2_W=a2,c2_b=ab2), a3,b3, (r1,r2), (cl1,cl2,e1,e2)
'''
Path('/work/merge_weights.py').write_text(code)
exec(code)
net,w3,b3,maps,info=front()
print('Front-end weighted tensor errors:',info[2:])
for l,cl in zip(('c1','c2'),info[:2]):
    print(l,'clusters:',cl)
    print(l,'cross-source clusters:',sum(any(i<48 for i in c) and any(i>=48 for i in c) for c in cl))
for p in ('A','B'):
    f,b,h,hb,keep,r=fc_select(p)
    print(p,'FC kept',keep.tolist(),'folded discarded',int(np.count_nonzero(r)-32))
np.savez('/work/front.npz',**net,w3_full=w3,b3_full=b3,R1=maps[0],R2=maps[1])
