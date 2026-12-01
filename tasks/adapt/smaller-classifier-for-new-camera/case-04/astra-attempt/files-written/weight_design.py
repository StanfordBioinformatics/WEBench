
import numpy as np

def attenuation(kh,kw,size,dilation=1):
    y=(np.arange(kh)-kh//2)*dilation
    x=(np.arange(kw)-kw//2)*dilation
    return (1-np.abs(y)/size)[:,None]*(1-np.abs(x)/size)[None,:]

def spatial_metric(kh,kw,length=1.5):
    y,x=np.meshgrid(np.arange(kh),np.arange(kw),indexing="ij")
    return np.exp(-(np.abs(y.ravel()[:,None]-y.ravel()[None,:])+
                    np.abs(x.ravel()[:,None]-x.ravel()[None,:]))/length)

def project(w, dilation=1, width=.85, size=16, ridge=.004):
    kh,kw=w.shape[-2:]
    f=np.fft.fftfreq(64)*2*np.pi
    fy,fx=np.meshgrid(f,f,indexing="ij")
    y,x=np.meshgrid((np.arange(kh)-kh//2)*dilation,
                    (np.arange(kw)-kw//2)*dilation,indexing="ij")
    ty,tx=np.meshgrid(np.arange(-1,2),np.arange(-1,2),indexing="ij")
    sa=attenuation(kh,kw,size,dilation).ravel()
    ta=attenuation(3,3,size).ravel()
    old=np.exp(1j*(y.ravel()[:,None,None]*fy+x.ravel()[:,None,None]*fx))*sa[:,None,None]
    new=np.exp(1j*(ty.ravel()[:,None,None]*fy+tx.ravel()[:,None,None]*fx))*ta[:,None,None]
    metric=np.exp(-width**2*(fy**2+fx**2))
    metric/=metric.sum()
    h=np.einsum("kuv,luv,uv->kl",new.conj(),new,metric).real
    rhs=np.einsum("kuv,luv,uv->kl",new.conj(),old,metric).real
    lhs=np.block([[h+ridge*np.eye(9),ta[:,None]],
                  [ta[None,:],np.zeros((1,1))]])
    transform=np.linalg.solve(lhs,np.vstack([rhs,sa[None,:]]))[:9]
    result=np.einsum("oik,lk->oil",w.reshape(*w.shape[:2],-1),transform).reshape(*w.shape[:2],3,3)
    return result

def dc(w,size):
    return np.einsum("oiyx,yx->oi",w,attenuation(*w.shape[-2:],size))

def embedding(w,center,input_gram=None,length=1.5):
    o,i,kh,kw=w.shape
    sp=spatial_metric(kh,kw,length)
    ls=np.linalg.cholesky(sp+1e-9*np.eye(kh*kw))
    z=w.reshape(o,i,-1)@ls
    if input_gram is not None:
        li=np.linalg.cholesky(input_gram+1e-8*np.eye(i))
        z=np.einsum("oik,ij->ojk",z,li)
    return np.c_[z.reshape(o,-1),center]

def merge(w,b,mu,k,importance,center,embed=None,pool_scale=1.0):
    wn=w/mu[:,None,None,None]
    bn=b/mu
    cn=center/mu
    v=embedding(wn,cn) if embed is None else embed
    importance=np.maximum(importance,1e-8)
    mass=(mu*importance)**2
    mass/=np.mean(mass)
    groups=[[i] for i in range(len(mu))]
    means=v.copy(); masses=mass.copy()
    while len(groups)>k:
        d=((means[:,None,:]-means[None,:,:])**2).sum(2)
        cost=d*(masses[:,None]*masses[None,:])/(masses[:,None]+masses[None,:])
        np.fill_diagonal(cost,np.inf)
        p,q=np.unravel_index(np.argmin(cost),cost.shape)
        if p>q:p,q=q,p
        m=masses[p]+masses[q]
        means[p]=(masses[p]*means[p]+masses[q]*means[q])/m
        masses[p]=m
        groups[p]=groups[p]+groups[q]
        means=np.delete(means,q,axis=0); masses=np.delete(masses,q)
        del groups[q]
    labels=np.zeros(len(mu),dtype=int)
    for j,g in enumerate(groups):labels[g]=j
    # Lloyd refinement minimizes only the weighted kernel reconstruction objective.
    for _ in range(30):
        means=np.array([np.average(v[labels==j],axis=0,weights=mass[labels==j]) for j in range(k)])
        distance=((v[:,None,:]-means[None,:,:])**2).sum(2)
        new=np.argmin(distance,axis=1)
        if len(np.unique(new))<k or np.array_equal(new,labels):break
        labels=new
    proto_w=np.zeros((k,*w.shape[1:]))
    proto_b=np.zeros(k)
    gains=np.zeros(k)
    expansion=np.zeros((len(mu),k))
    for j in range(k):
        ids=np.flatnonzero(labels==j); ww=mass[ids]
        proto_w[j]=np.average(wn[ids],axis=0,weights=ww)
        proto_b[j]=np.average(bn[ids],weights=ww)
        vv=np.average(v[ids],axis=0,weights=ww)
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=ww))
        gains[j]=min(1.6,rms/max(np.linalg.norm(vv),1e-9))
        proto_w[j]*=gains[j]*pool_scale
        proto_b[j]*=gains[j]*pool_scale
        expansion[ids,j]=mu[ids]
    err=sum(mass[i]*np.sum((v[i]-means[labels[i]])**2) for i in range(len(mu)))
    denom=np.sum(mass[:,None]*v*v)
    info=np.array([np.sqrt(err/denom),gains.min(),np.median(gains),gains.max()])
    return proto_w,proto_b,expansion,info

def gram_from_filters(w):
    z=w.reshape(len(w),-1)
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-10)
    return .5*np.eye(len(w))+.5*z@z.T

def refine_expansion(v,mu,importance,initial,max_neighbors=4,ridge=.04):
    from scipy.optimize import nnls
    n,k=initial.shape
    labels=np.argmax(initial,axis=1)
    mass=(mu*np.maximum(importance,1e-8))**2
    mass/=mass.mean()
    proto=[]
    for j in range(k):
        ids=np.flatnonzero(labels==j)
        av=np.average(v[ids],axis=0,weights=mass[ids])
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=mass[ids]))
        gain=min(1.6,rms/max(np.linalg.norm(av),1e-9))
        proto.append(gain*av)
    proto=np.array(proto)
    vn=np.maximum(np.linalg.norm(v,axis=1),1e-9)
    pn=np.maximum(np.linalg.norm(proto,axis=1),1e-9)
    cosine=(v@proto.T)/(vn[:,None]*pn[None,:])
    A=np.zeros((n,k))
    for i in range(n):
        candidates=np.argsort(-cosine[i])[:max_neighbors]
        if labels[i] not in candidates:
            candidates[-1]=labels[i]
        candidates=np.unique(candidates)
        anchor=(candidates==labels[i]).astype(float)
        lam=ridge*vn[i]**2
        lhs=np.vstack([proto[candidates].T,np.sqrt(lam)*np.eye(len(candidates))])
        rhs=np.r_[v[i],np.sqrt(lam)*anchor]
        coef=nnls(lhs,rhs,maxiter=1000)[0]
        A[i,candidates]=coef
    error=np.sqrt(np.sum(mass[:,None]*(v-A@proto)**2)/np.sum(mass[:,None]*v**2))
    E=mu[:,None]*A
    offset=mu-E.sum(1)
    return E,offset,error

def factor_merge(w,b,mu,k,importance,v,pool_scale=1.0,steps=12):
    _,_,E0,_=merge(w,b,mu,k,importance,np.zeros(len(mu)),embed=v,pool_scale=1.0)
    labels=np.argmax(E0,axis=1)
    mass=(mu*np.maximum(importance,1e-8))**2
    mass/=mass.mean()
    C0=np.zeros((k,len(mu)))
    for j in range(k):
        ids=np.flatnonzero(labels==j)
        av=np.average(v[ids],axis=0,weights=mass[ids])
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=mass[ids]))
        g=min(1.6,rms/max(np.linalg.norm(av),1e-9))
        C0[j,ids]=g*mass[ids]/mass[ids].sum()
    C=C0.copy()
    U0=C0@v
    desired_norm=np.linalg.norm(U0,axis=1)
    vn=np.maximum(np.linalg.norm(v,axis=1),1e-10)
    anchor=np.eye(k)[labels]
    A=anchor.copy()
    for iteration in range(steps+1):
        U=C@v
        un=np.maximum(np.linalg.norm(U,axis=1),1e-10)
        cosine=(v@U.T)/(vn[:,None]*un[None,:])
        newA=np.zeros_like(A)
        for i in range(len(mu)):
            ids=np.argsort(-cosine[i])[:4]
            if labels[i] not in ids: ids[-1]=labels[i]
            ids=np.unique(ids)
            lam=.06*vn[i]**2
            lhs=np.vstack([U[ids].T,np.sqrt(lam)*np.eye(len(ids))])
            rhs=np.r_[v[i],np.sqrt(lam)*anchor[i,ids]]
            a=nnls(lhs,rhs,maxiter=1000)[0]
            if a.sum()>1.5:a*=1.5/a.sum()
            newA[i,ids]=a
        A=newA
        if iteration==steps:break
        lhs=A.T@(mass[:,None]*A)+.3*np.eye(k)
        rhs=A.T*mass[None,:]+.3*C0
        fit=np.linalg.solve(lhs,rhs)
        # Anchor the updated prototypes to the original clustered directions.
        C=.5*C0+.5*fit
        U=C@v
        C*= (desired_norm/np.maximum(np.linalg.norm(U,axis=1),1e-10))[:,None]
    wn=w/mu[:,None,None,None]
    bn=b/mu
    target_w=np.einsum("jo,oiyx->jiyx",C,wn)*pool_scale
    target_b=(C@bn)*pool_scale
    E=mu[:,None]*A
    offset=mu-E.sum(1)
    error=np.sqrt(np.sum(mass[:,None]*(v-A@(C@v))**2)/np.sum(mass[:,None]*v*v))
    U=C@v
    angles=np.sum(U*U0,axis=1)/(np.linalg.norm(U,axis=1)*np.linalg.norm(U0,axis=1))
    return target_w,target_b,E,offset,error,angles

from scipy.optimize import nnls
