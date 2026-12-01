
import numpy as np
from scipy.fft import dctn

def desc(w,b,power,G=None,mean_weight=0.):
    v=w
    if G is not None:
        e,u=np.linalg.eigh(G)
        root=(u*np.sqrt(np.maximum(e,1e-10)))@u.T
        v=np.einsum('oihw,ij->ojhw',w,root)
    z=dctn(v,axes=(-2,-1),norm='ortho')
    yy,xx=np.indices(w.shape[-2:])
    z=z/(1+yy**2+xx**2)**(power/4)
    parts=[z.reshape(len(w),-1),b[:,None]]
    if mean_weight:
        parts.append(mean_weight*w.sum(1).reshape(len(w),-1))
    return np.concatenate(parts,axis=1)

def simplex(z):
    u=-np.sort(-z,axis=1)
    css=np.cumsum(u,axis=1)-1.
    js=np.arange(1,z.shape[1]+1)
    ok=u-css/js>0
    rho=ok.sum(1)-1
    theta=css[np.arange(len(z)),rho]/(rho+1)
    return np.maximum(z-theta[:,None],0.)

def reduce_layer(w,b,nxt,target,power,G,mean_weight,reg=0.5,mode='simplex',maxsize=5,next_sensitivity=None):
    v=desc(w,b,power,G,mean_weight)
    d=np.maximum(np.linalg.norm(v,axis=1),1e-10)
    v=v/d[:,None]; wn=w/d[:,None,None,None]; bn=b/d

    sensitivity=np.ones(len(nxt)) if next_sensitivity is None else next_sensitivity
    weighted_next=nxt*np.sqrt(sensitivity).reshape((-1,)+(1,)*(nxt.ndim-1))
    on=np.sqrt((weighted_next*weighted_next).sum(axis=tuple(i for i in range(nxt.ndim) if i!=1)))
    out_vectors=np.moveaxis(weighted_next,1,0).reshape(len(w),-1)*d[:,None]

    sal=np.maximum((on*d)**2,1e-9)
    clusters=[([i],sal[i],v[i].copy()) for i in range(len(w))]
    cs=[]
    while len(clusters)>target:
        c=np.array([x[2] for x in clusters]); q=np.array([x[1] for x in clusters])
        sizes=np.array([len(x[0]) for x in clusters])
        dd=np.maximum((c*c).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*c@c.T,0)
        cost=dd*q[:,None]*q[None,:]/(q[:,None]+q[None,:])

        ov=np.array([out_vectors[c[0]].sum(0) for c in clusters])
        ov/=np.maximum(np.linalg.norm(ov,axis=1,keepdims=True),1e-20)
        # Blended tensor-product and filter-distance merge criterion.
        cost*=1.-0.5*(ov@ov.T)
        cost[sizes[:,None]+sizes[None,:]>maxsize]=np.inf
        cost[np.tril_indices(len(clusters))]=np.inf
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        ia,qa,va=clusters[i]; ib,qb,vb=clusters[j]
        cs.append(float(va@vb/np.linalg.norm(va)/np.linalg.norm(vb)))
        clusters[i]=(ia+ib,qa+qb,(qa*va+qb*vb)/(qa+qb))
        clusters.pop(j)
    clusters.sort(key=lambda c:min(c[0]))
    nw=[];nb=[];P0=np.zeros((len(w),target))
    for k,(ids,q,c) in enumerate(clusters):
        ww=np.average(wn[ids],axis=0,weights=sal[ids])
        bb=np.average(bn[ids],weights=sal[ids])
        cn=np.linalg.norm(desc(ww[None],np.array([bb]),power,G,mean_weight))
        nw.append(ww/cn); nb.append(bb/cn); P0[ids,k]=1.
    nw=np.array(nw);nb=np.array(nb)
    nv=desc(nw,nb,power,G,mean_weight)
    gram=nv@nv.T
    H=gram+reg*np.eye(target); R=v@nv.T+reg*P0
    if mode=='simplex':
        P=P0.copy()
        step=1/np.linalg.eigvalsh(H)[-1]
        for it in range(500):
            PP=simplex(P-step*(P@H-R))
            if np.max(np.abs(PP-P))<1e-10: break
            P=PP
    elif mode=='affine':
        inv=np.linalg.inv(H)
        P=R@inv
        direction=inv@np.ones(target)
        P+=(1-P.sum(1))[:,None]*direction[None,:]/direction.sum()
    elif mode=='hard':
        P=P0
    else: raise ValueError(mode)

    # Alternating factorization of weight tensors, not outputs or activations.
    nw0=nw.copy(); nb0=nb.copy(); nv0=nv.copy()
    mass=P0.T@sal
    beta=0.25
    def objective(P,nv):
        return float((sal[:,None]*(v-P@nv)**2).sum()
                     +reg*(sal[:,None]*(P-P0)**2).sum()
                     +beta*(mass[:,None]*(nv-nv0)**2).sum())
    initial_obj=objective(P,nv)
    best=(initial_obj,nw.copy(),nb.copy(),nv.copy(),P.copy())
    hist=[initial_obj/sal.sum()]
    for outer in range(24):
        Hproto=P.T@(sal[:,None]*P)+beta*np.diag(mass)
        rhsw=P.T@(sal[:,None]*wn.reshape(len(w),-1))+beta*mass[:,None]*nw0.reshape(target,-1)
        rhsb=P.T@(sal*bn)+beta*mass*nb0
        nw=np.linalg.solve(Hproto,rhsw).reshape(nw.shape)
        nb=np.linalg.solve(Hproto,rhsb)
        nv=desc(nw,nb,power,G,mean_weight)
        scales=np.linalg.norm(nv,axis=1)
        nw/=scales[:,None,None,None]; nb/=scales; nv/=scales[:,None]
        gram=nv@nv.T
        H=gram+reg*np.eye(target); R=v@nv.T+reg*P0
        inv=np.linalg.inv(H)
        P=R@inv
        direction=inv@np.ones(target)
        P+=(1-P.sum(1))[:,None]*direction[None,:]/direction.sum()
        obj=objective(P,nv)
        hist.append(obj/sal.sum())
        if obj<best[0]:
            best=(obj,nw.copy(),nb.copy(),nv.copy(),P.copy())
    _,nw,nb,nv,P=best
    gram=nv@nv.T
    sv=np.linalg.svd(np.sqrt(sal)[:,None]*v,compute_uv=False)
    rank_floor=float((sv[target:]**2).sum()/sal.sum())

    nnext=np.einsum('oi...,ij->oj...',nxt,d[:,None]*P)
    err=np.linalg.norm(v-P@nv,axis=1)
    prior=np.linalg.norm(v-P0@nv,axis=1)
    deviation=np.linalg.norm(P-P0,axis=1)
    meta=dict(clusters=[c[0] for c in clusters],mergecos=cs,
              error=err.tolist(),prior_error=prior.tolist(),map_deviation=deviation.tolist(),
              weighted_error=float(np.sum(sal*err**2)/sal.sum()),
              map_min=float(P.min()),map_max=float(P.max()), rank_floor=rank_floor, objective_history=hist, selected_objective=best[0]/sal.sum())
    # A PSD, weight-derived channel metric, regularized toward independent channels.
    ng=.5*np.eye(target)+.5*gram
    return nw,nb,nnext,ng,meta

def build(spec):
    S=np.load('/work/sources.npz')
    active={p:np.sort(np.argsort(np.linalg.norm(S[p+'_f1_W'],axis=1))[-32:]) for p in ['A','B']}
    w1=np.concatenate([S[p+'_c1_W'] for p in ['A','B']])
    b1=np.concatenate([S[p+'_c1_b'] for p in ['A','B']])
    w2=np.zeros((64,32,5,3)); b2=np.concatenate([S[p+'_c2_b'] for p in ['A','B']])
    w3=np.zeros((128,64,3,3)); b3=np.concatenate([S[p+'_c3_b'] for p in ['A','B']])
    wf=np.zeros((64,128,16)); bf=np.zeros(64)
    wo=np.zeros((10,64)); bo=np.concatenate([S[p+'_f2_b'] for p in ['A','B']])
    for q,p in enumerate(['A','B']):
        w2[q*32:(q+1)*32,q*16:(q+1)*16]=S[p+'_c2_W']
        w3[q*64:(q+1)*64,q*32:(q+1)*32]=S[p+'_c3_W']
        wf[q*32:(q+1)*32,q*64:(q+1)*64]=S[p+'_f1_W'][active[p]].reshape(32,64,16)
        bf[q*32:(q+1)*32]=S[p+'_f1_b'][active[p]]
        wo[q*5:(q+1)*5,q*32:(q+1)*32]=S[p+'_f2_W'][:,active[p]]

    for q,p in enumerate(['A','B']):
        weak=np.linalg.norm(S[p+'_f1_W'][active[p]],axis=1)<0.9
        rows=q*32+np.flatnonzero(weak)
        wf[rows]=0.; bf[rows]=0.; wo[:,rows]=0.
    centered=wo.copy()
    for q in range(2):
        centered[q*5:(q+1)*5]-=centered[q*5:(q+1)*5].mean(0,keepdims=True)
    s_f=(centered**2).sum(0)
    s_3=(wf**2*s_f[:,None,None]).sum((0,2))
    s_2=(w3**2*s_3[:,None,None,None]).sum((0,2,3))
    metas=[]
    G=None
    w1,b1,w2,G,m=reduce_layer(w1,b1,w2,16,spec['power'][0],G,spec['mean'][0],spec['reg'],spec['mode'],next_sensitivity=s_2)
    metas.append(m)
    w2,b2,w3,G,m=reduce_layer(w2,b2,w3,32,spec['power'][1],G,spec['mean'][1],spec['reg'],spec['mode'],next_sensitivity=s_3)
    metas.append(m)
    w3,b3,wf,G,m=reduce_layer(w3,b3,wf,64,spec['power'][2],G,spec['mean'][2],spec['reg'],spec['mode'],next_sensitivity=s_f)
    metas.append(m)
    for q in range(2):
        wo[q*5:(q+1)*5]-=wo[q*5:(q+1)*5].mean(0,keepdims=True)
        bo[q*5:(q+1)*5]-=bo[q*5:(q+1)*5].mean()
    out=dict(c1_W=w1,c1_b=b1,c2_W=w2,c2_b=b2,c3_W=w3,c3_b=b3,
             f1_W=wf.reshape(64,1024),f1_b=bf,f2_W=wo,f2_b=bo)
    return out,metas
