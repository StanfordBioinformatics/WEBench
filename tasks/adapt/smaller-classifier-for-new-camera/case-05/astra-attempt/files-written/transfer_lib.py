
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr

def psdroot(A):
    e,v=np.linalg.eigh((A+A.T)*.5)
    return (v*np.sqrt(np.maximum(e,1e-10)))@v.T

def coords(kh,kw,dilation=1):
    return np.array([(dilation*(y-kh//2),dilation*(x-kw//2))
                     for y in range(kh) for x in range(kw)],float)

def space(a,b,ell=1.1,long=4.):
    d=((a[:,None,:]-b[None,:,:])**2).sum(-1)
    return .65*np.exp(-d/(2*ell**2))+.35*np.exp(-d/(2*long**2))

def pool_expansion(c,pool):
    if not pool:
        return c,np.eye(len(c))
    pts=[]; mat=np.zeros((len(c),4*len(c)))
    for i,p in enumerate(c):
        for j,offset in enumerate([[0,0],[0,1],[1,0],[1,1]]):
            pts.append(p+offset); mat[i,4*i+j]=.25
    return np.array(pts),mat

def spatial_gram(ca,cb,ell=1.1,long=4.,pa=False,pb=False):
    a,P=pool_expansion(ca,pa); b,Q=pool_expansion(cb,pb)
    return P@space(a,b,ell,long)@Q.T

def project_spatial(w,dilation=1,ell=1.1,long=4.,
                    source_pool=False,target_pool=False,ridge=.035):
    old=coords(w.shape[2],w.shape[3],dilation)
    new=coords(3,3)
    Rnn=spatial_gram(new,new,ell,long,target_pool,target_pool)
    Ron=spatial_gram(old,new,ell,long,source_pool,target_pool)
    # DC-preserving constrained regularized projection of filter tensors.
    G=Rnn+ridge*np.eye(9)
    Gi=np.linalg.inv(G)
    T=Ron@Gi
    one=np.ones(9)
    T+=(1-T@one)[:,None]*(Gi@one)[None,:]/(one@Gi@one)
    z=w.reshape(w.shape[0],w.shape[1],-1)@T
    return z.reshape(w.shape[0],w.shape[1],3,3),T

def gram(w,C,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(w.shape[2],w.shape[3],dilation)
    R=spatial_gram(p,p,ell,long,pool,pool)
    a=w.reshape(w.shape[0],w.shape[1],-1)
    b=np.einsum("oiu,ij,uv->ojv",a,C,R,optimize=True)
    return np.einsum("oiu,piu->op",b,a,optimize=True)

def metric(C,kh=3,kw=3,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(kh,kw,dilation)
    return np.kron(C,spatial_gram(p,p,ell,long,pool,pool))

def angular_metric(G,offset,factor=1.):
    # A fixed positive-semidefinite angular transform of a kernel Gram matrix.
    norm=np.sqrt(np.maximum(np.diag(G),1e-12))
    r=np.clip(G/np.outer(norm,norm),-1,1)
    F=np.sqrt(np.maximum(0,1-r*r))+(np.pi-np.arccos(r))*r-1
    F/=np.pi-1
    sd=np.sqrt(np.pi-1)*np.asarray(offset)*factor
    C=F*np.outer(sd,sd)
    C=(C+C.T)*.5
    e,v=np.linalg.eigh(C)
    return (v*np.maximum(e,1e-8))@v.T

def occupancy(kh,kw,size,dilation=1):
    c=coords(kh,kw,dilation)
    return np.maximum(0,1-np.abs(c[:,0])/size)*np.maximum(0,1-np.abs(c[:,1])/size)

def dc(w,size=None,dilation=1):
    a=w.reshape(w.shape[0],w.shape[1],-1)
    if size is None:return a.sum(-1)
    return a@occupancy(w.shape[2],w.shape[3],size,dilation)

def pool_shift(w,C,ell=1.1,long=4.,dilation=1):
    p=coords(w.shape[2],w.shape[3],dilation)
    a=w.reshape(w.shape[0],w.shape[1],-1)
    v=[]
    R=space(p,p,ell,long)
    for off in [[0,1],[1,0]]:
        Rcross=space(p,p+off,ell,long)
        D=2*R-Rcross-Rcross.T
        v.append(np.einsum("oiu,ij,uv,ojv->o",a,C,D,a,optimize=True))
    return (np.sqrt(np.maximum(v[0],0))+np.sqrt(np.maximum(v[1],0)))/np.sqrt(2*np.pi)

def conic_compress(w,beta,offset,k,M,importance=None,steps=24):
    # Sparse nonnegative factorization of augmented weight rows in metric M.
    n=len(w); flat=w.reshape(n,-1)
    L=psdroot(M)
    sig=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",flat,M,flat),1e-10))
    X=np.c_[flat/sig[:,None],beta/sig]
    Xw=np.c_[flat@L/sig[:,None],beta/sig]
    if importance is None: importance=np.ones(n)
    weights=np.maximum(importance*sig,1e-8)
    weights=np.clip(weights/np.median(weights),.4,2.5)**2
    # Weighted Ward initialization, computed entirely from augmented filters.
    groups=[[i] for i in range(n)]
    while len(groups)>k:
        means=np.array([np.average(Xw[g],axis=0,weights=weights[g]) for g in groups])
        mass=np.array([weights[g].sum() for g in groups])
        D=((means[:,None]-means[None,:])**2).sum(-1)
        D*=mass[:,None]*mass[None,:]/(mass[:,None]+mass[None,:])
        np.fill_diagonal(D,np.inf)
        i,j=np.unravel_index(np.argmin(D),D.shape)
        if i>j:i,j=j,i
        groups[i]+=groups[j];groups.pop(j)
    Y=np.array([np.average(X[g],axis=0,weights=weights[g]) for g in groups])
    Y0=Y.copy()
    P=np.zeros((n,k))
    for j,g in enumerate(groups):P[g,j]=1
    for it in range(steps):
        Yw=np.c_[Y[:,:-1]@L,Y[:,-1]]
        YY=Yw@Yw.T; XY=Xw@Yw.T
        newP=np.zeros_like(P)
        for i in range(n):
            score=XY[i]/np.sqrt(np.maximum(np.diag(YY),1e-12))
            choices=np.argsort(score)[-6:]
            bestloss=np.inf; best=None
            for j in choices:
                p=max(0,XY[i,j]/(YY[j,j]+.025))
                loss=p*p*YY[j,j]-2*p*XY[i,j]
                if loss<bestloss:bestloss=loss;best=(j,p,-1,0.)
            for jj in range(len(choices)):
                for kk in range(jj):
                    j,l=choices[jj],choices[kk]
                    ab=np.linalg.solve(YY[np.ix_([j,l],[j,l])]+.025*np.eye(2),XY[i,[j,l]])
                    if np.min(ab)<0:continue
                    loss=ab@YY[np.ix_([j,l],[j,l])]@ab-2*ab@XY[i,[j,l]]+.012
                    if loss<bestloss:bestloss=loss;best=(j,ab[0],l,ab[1])
            j,p,l,q=best;newP[i,j]=p
            if l>=0:newP[i,l]=q
        P=newP
        reg=.07
        Y=np.linalg.solve(P.T@(weights[:,None]*P)+reg*np.eye(k),
                          P.T@(weights[:,None]*X)+reg*Y0)
        norms=np.sqrt(np.maximum(np.einsum("oi,ij,oj->o",Y[:,:-1],M,Y[:,:-1]),1e-10))
        Y/=norms[:,None]
        P*=norms[None,:]
    # One common positive scale is a ReLU-preserving gauge transformation.
    scale=np.exp(np.average(np.log(sig),weights=weights))
    out=Y[:,:-1]*scale
    newbeta=Y[:,-1]*scale
    Pfull=P*sig[:,None]/scale
    share=weights[:,None]*P
    base=(offset-.5*beta)/sig
    newoff=scale*(share.T@base)/np.maximum(share.sum(0),1e-10)+.5*newbeta
    newoff=np.maximum(newoff,.025)
    residual=Xw-P@np.c_[Y[:,:-1]@L,Y[:,-1]]
    relerr=np.sqrt(np.sum(weights[:,None]*residual**2)/np.sum(weights[:,None]*Xw**2))
    print("conic",n,"->",k,"relative tensor error",round(float(relerr),4),
          "offset range",np.round([newoff.min(),newoff.max()],4))
    return out.reshape((k,)+w.shape[1:]),newbeta,newoff,Pfull

def compose(a,b):
    # a(b(x)); both are cross-correlation weight tensors.
    o,m,ah,aw=a.shape; mm,i,bh,bw=b.shape
    assert m==mm
    c=np.zeros((o,i,ah+bh-1,aw+bw-1))
    for y in range(ah):
        for x in range(aw):
            for u in range(bh):
                for v in range(bw):
                    c[:,:,y+u,x+v]+=a[:,:,y,x]@b[:,:,u,v]
    return c

def full4(S):
    out=np.zeros((96,96,3,3))
    for g in range(4):
        out[g*24:g*24+24,g*24:g*24+24]=S["conv4_w"][g*24:g*24+24]
    return out


def gaussian_width4(G):
    # E[max of four centered Gaussian projections], determined solely by their Gram matrix.
    # Conditional two-dimensional orthant probabilities give a closed-form pair sum.
    G=np.asarray(G)
    result=np.zeros(G.shape[:-2])
    for i in range(4):
        for j in range(i):
            others=[k for k in range(4) if k not in (i,j)]
            a,b=others
            vd=np.maximum(G[...,i,i]+G[...,j,j]-2*G[...,i,j],1e-14)
            va=G[...,i,i]+G[...,a,a]-2*G[...,i,a]
            vb=G[...,i,i]+G[...,b,b]-2*G[...,i,b]
            cab=G[...,i,i]-G[...,i,b]-G[...,a,i]+G[...,a,b]
            cad=G[...,i,i]-G[...,i,j]-G[...,a,i]+G[...,a,j]
            cbd=G[...,i,i]-G[...,i,j]-G[...,b,i]+G[...,b,j]
            ca=np.maximum(va-cad*cad/vd,1e-14)
            cb=np.maximum(vb-cbd*cbd/vd,1e-14)
            rho=np.clip((cab-cad*cbd/vd)/np.sqrt(ca*cb),-1,1)
            result+=np.sqrt(vd/(2*np.pi))*(.25+np.arcsin(rho)/(2*np.pi))
    return result

def pool_kernel_metric(c,ell,long):
    R=space(c,c,ell,long)
    Ra=spatial_gram(c,c,ell,long,True,True)
    # Fixed Gaussian-max variance interpolation; no fitted behavioral quantities.
    return Ra+.34*(R-Ra)

def gram(w,C,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(w.shape[2],w.shape[3],dilation)
    R=pool_kernel_metric(p,ell,long) if pool else space(p,p,ell,long)
    a=w.reshape(w.shape[0],w.shape[1],-1)
    b=np.einsum("oiu,ij,uv->ojv",a,C,R,optimize=True)
    return np.einsum("oiu,piu->op",b,a,optimize=True)

def metric(C,kh=3,kw=3,ell=1.1,long=4.,dilation=1,pool=False):
    p=coords(kh,kw,dilation)
    R=pool_kernel_metric(p,ell,long) if pool else space(p,p,ell,long)
    return np.kron(C,R)

def pool_shift(w,C,ell=1.1,long=4.,dilation=1):
    p=coords(w.shape[2],w.shape[3],dilation)
    phases=np.array([[0,0],[0,1],[1,0],[1,1]])
    a=w.reshape(w.shape[0],w.shape[1],-1)
    G=np.zeros((len(w),4,4))
    for i in range(4):
        for j in range(i+1):
            R=space(p+phases[i],p+phases[j],ell,long)
            G[:,i,j]=G[:,j,i]=np.einsum("oiu,ij,uv,ojv->o",a,C,R,a,optimize=True)
    return gaussian_width4(G)

def finite_gram(w,C,ell=1.1,long=4.,size=8):
    p=coords(w.shape[2],w.shape[3])
    span=np.maximum(np.maximum(p[:,None,:],p[None,:,:]),0)-np.minimum(np.minimum(p[:,None,:],p[None,:,:]),0)
    occ=np.prod(np.maximum(0,1-span/size),axis=-1)
    R=space(p,p,ell,long)*occ
    a=w.reshape(w.shape[0],w.shape[1],-1)
    b=np.einsum("oiu,ij,uv->ojv",a,C,R,optimize=True)
    return np.einsum("oiu,piu->op",b,a,optimize=True)
