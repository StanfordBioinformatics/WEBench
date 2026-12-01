
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import cho_factor, cho_solve
import json
Z=np.load('/work/source_weights.npz')
AN=np.load('/work/weight_analysis.npz')
LOG={}
BETA=0.5
EPS=1.e-10

def full(l):
    w=Z[f'conv{l}_w'].copy()
    if l!=4: return w
    t=np.zeros((96,96,3,3))
    for g in range(4): t[g*24:g*24+24,g*24:g*24+24]=w[g*24:g*24+24]
    t[np.arange(96),np.arange(96),1,1]+=1.
    return t

def ps(ys,xs):
    return np.array([(y,x) for y in ys for x in xs],dtype=float)

POS={1:ps(range(-1,2),range(-2,3)),
     2:ps(range(-2,3),range(-1,2)),
     3:ps([-2,0,2],[-2,0,2]),
     4:ps(range(-1,2),range(-1,2)),
     5:ps([0],range(-3,4)),
     6:ps(range(-3,4),[0])}
TP=ps(range(-1,2),range(-1,2))
ELL={1:2.,2:1.3,3:2.,4:2.2,5:2.,6:2.}
MU={i:AN[f'm{i}'].copy() for i in range(1,6)}
MU[3]/=1.8

def metric(p,q,ell,floor=.2,nugget=.02):
    d2=np.sum((p[:,None,:]-q[None,:,:])**2,axis=-1)
    return floor+(1-floor-nugget)*np.exp(-d2/(2*ell**2))+nugget*(d2<1.e-15)

def chol(a):
    a=(a+a.T)*.5
    return np.linalg.cholesky(a+max(np.trace(a)/len(a),1.e-12)*1.e-9*np.eye(len(a)))

def gram(w,C,R):
    # Frobenius Gram of convolution tensors in a fixed separable metric.
    Lc=chol(C); Lr=chol(R)
    v=np.einsum('ois,ij->ojs',w,Lc,optimize=True)
    v=np.einsum('ois,st->oit',v,Lr,optimize=True).reshape(len(w),-1)
    return v@v.T

def feature_metric(G,m,residual=False):
    d=np.sqrt(np.maximum(np.diag(G),EPS))
    c=np.clip(G/np.outer(d,d),-1.,1.)
    if residual: c=.8*c+.1*c*c+.1*np.eye(len(c))
    else: c=.6*c+.25*c*c+.15*np.eye(len(c))
    # A PSD weight-geometry metric, not measured activation covariance.
    return c*np.outer(m,m)

def finite_vec(p,h,n,stride):
    a=stride*np.arange(n)
    return np.array([np.mean((a+y>=0)&(a+y<h))*np.mean((a+x>=0)&(a+x<h))
                     for y,x in p])


def gridmetric(p,q,ell,h,n,stride):
    t=stride*np.arange(n)
    vy=((t[None,:]+p[:,0,None]>=0)&(t[None,:]+p[:,0,None]<h)).astype(float)
    vx=((t[None,:]+p[:,1,None]>=0)&(t[None,:]+p[:,1,None]<h)).astype(float)
    uy=((t[None,:]+q[:,0,None]>=0)&(t[None,:]+q[:,0,None]<h)).astype(float)
    ux=((t[None,:]+q[:,1,None]>=0)&(t[None,:]+q[:,1,None]<h)).astype(float)
    return metric(p,q,ell)*(vy@uy.T/n)*(vx@ux.T/n)

GRIDS={1:(64,32,2),2:(32,16,2),3:(16,16,1),4:(8,8,1),5:(8,8,1),6:(8,8,1)}

def tensor_cross(a,b,C,R,importance):
    return np.einsum('ois,ij,st,ojt,o->',a,C,R,b,importance,optimize=True)

def project(w,p,ell,h,n,stride):
    R=gridmetric(p,p,ell,h,n,stride)
    G=gridmetric(TP,TP,ell,h,n,stride)
    cross=gridmetric(p,TP,ell,h,n,stride)
    inv=np.linalg.inv(G+1.e-8*np.eye(9))
    out=np.einsum('ois,st->oit',w,cross@inv,optimize=True)
    # Preserve each kernel's finite-grid coefficient sum.
    fs=finite_vec(p,h,n,stride); ft=finite_vec(TP,h,n,stride)
    q=inv@ft; q/=ft@q
    err=np.einsum('ois,s->oi',w,fs)-np.einsum('ois,s->oi',out,ft)
    out+=err[:,:,None]*q
    return out,G,R

def sep_factor(w,C,G,importance,steps=45,Hout=None):
    """Alternating least squares between weight tensors only."""
    O,I,_=w.shape
    L=chol(G)
    E=w@L
    imp=importance/np.mean(importance)
    sw=np.sqrt(imp)
    Hout=np.diag(imp) if Hout is None else Hout
    LH=chol(Hout).T
    D=np.zeros((I,9)); P=np.zeros((O,I))
    for i in range(I):
        u,s,v=np.linalg.svd(LH@E[:,i,:],full_matrices=False)
        D[i]=v[0]
        P[:,i]=np.linalg.solve(LH,u[:,0]*s[0])
    EC=np.einsum('oik,ij->ojk',E,C,optimize=True)
    losses=[]
    den=np.einsum('oik,op,ij,pjk->',E,Hout,C,E,optimize=True)
    for it in range(steps):
        H=C*(D@D.T)
        ridge=max(np.trace(H)/I,EPS)*2.e-5
        rhs=np.einsum('oik,ik->oi',EC,D,optimize=True)
        P=np.linalg.solve(H+ridge*np.eye(I),rhs.T).T
        H=(P.T@Hout@P)*C
        ridge=max(np.trace(H)/I,EPS)*2.e-5
        rhs=np.einsum('io,ojk,ij->ik',P.T@Hout,E,C,optimize=True)
        D=np.linalg.solve(H+ridge*np.eye(I),rhs)
        dn=np.maximum(np.linalg.norm(D,axis=1),1.e-8)
        D/=dn[:,None]; P*=dn
        if it in [0,steps-1]:
            r=E-P[:,:,None]*D[None,:,:]
            losses.append(float(np.einsum('oik,op,ij,pjk->',r,Hout,C,r,optimize=True)/den))
    D=np.linalg.solve(L.T,D.T).T
    return P,D,losses

def select_channels(F,b,m,importance,r):
    n=len(F)
    if r==n: return np.arange(n),np.eye(n),0.
    # Nonnegative interpolation of augmented filter coefficient rows.
    data=np.c_[F,.25*b,1.0*np.linalg.norm(F,axis=1)]/m[:,None]
    norm=np.sum(data*data,axis=1)+EPS
    iw=importance*m*m
    iw/=np.mean(iw)
    coef=np.zeros((n,0))
    rem=data.copy()
    chosen=[]
    for k in range(r):
        cor=np.maximum(rem@data.T,0.)
        score=np.sum(iw[:,None]*cor**2,axis=0)/norm
        if chosen: score[chosen]=-1.
        j=int(np.argmax(score))
        chosen.append(j)
        B=data[chosen].T
        coef=np.zeros((n,len(chosen)))
        for i in range(n):
            if i in chosen:
                coef[i,chosen.index(i)]=1.
            else:
                coef[i]=nnls(B,data[i],maxiter=5000)[0]
        rem=data-coef@data[chosen]
    inds=np.array(chosen)
    A=coef*m[:,None]/m[inds][None,:]
    err=float(np.sum(iw[:,None]*rem**2)/np.sum(iw[:,None]*data**2))
    nrm=np.linalg.norm(F,axis=1)
    rex=F-A@F[inds]
    plain=float(np.sum(importance[:,None]*rex**2)/np.sum(importance[:,None]*F**2))
    excess=A@nrm[inds]-nrm
    excess_error=float(np.sum(importance*excess**2)/np.sum(importance*nrm**2))
    print('  interpolation diagnostics:', 'plain weight error',plain,
          'norm-excess error',excess_error,
          'center-ratio quantiles',np.round(np.quantile((A@m[inds])/m,[0,.25,.5,.75,1]),3),
          flush=True)
    LOG.setdefault('interpolation_diagnostics',[]).append(
        dict(n=len(F),r=r,plain_error=plain,norm_excess=excess_error))
    return inds,A,err


def refine_channels(F,b,m,importance,r,Hout=None):
    n,d=F.shape
    if r==n:
        return F.copy(),b.copy(),m.copy(),np.eye(n),0.,np.arange(n)
    ids,A,initial=select_channels(F,b,m,importance,r)
    target=np.c_[F,.25*b,m]
    B=target[ids].copy()
    targetnorm=np.linalg.norm(F,axis=1)
    importance=importance/np.mean(importance)
    Hout=np.diag(importance) if Hout is None else Hout
    from scipy.optimize import minimize

    def quad_terms(bb,AA):
        X=bb[:,:d]
        nx=np.sqrt(np.sum(X*X,axis=1)+1.e-16)
        nf=np.maximum(targetnorm,1.e-8)
        XB=X@X.T; XF=X@F.T
        Kb=XB**2/np.outer(nx,nx)
        cross=XF.T**2/np.outer(nf,nx)
        M=AA.T@(importance[:,None]*AA)
        N=AA.T*importance[None,:]
        val=np.sum(importance*nf*nf)-2*np.sum(importance[:,None]*AA*cross)+np.sum(M*Kb)
        ga=2*importance[:,None]*(AA@Kb-cross)
        S=((M*XB)/nx[None,:])@X-((N*XF)/nf[None,:])@F
        gb=4*S/nx[:,None]-2*(np.sum(S*X,axis=1)/nx**3)[:,None]*X
        return val,ga,gb

    def objective(x,AA):
        bb=x.reshape(r,d+2)
        bn=np.sqrt(np.sum(bb[:,:d]**2,axis=1)+1.e-16)
        residual=AA@bb-target
        nr=AA@bn-targetnorm
        val=np.sum(residual*(Hout@residual))+np.sum(importance*nr**2)
        grad=2*AA.T@Hout@residual
        grad[:,:d]+=2*((AA.T@(importance*nr))/bn)[:,None]*bb[:,:d]
        if BETA:
            qv,qa,qb=quad_terms(bb,AA)
            val+=BETA*qv
            grad[:,:d]+=BETA*qb
        return val,grad.ravel()
    bounds=[(None,None)]*(r*(d+2))
    for j in range(r): bounds[j*(d+2)+d+1]=(.015,3.)
    before=objective(B.ravel(),A)[0]
    for it in range(12):
        bn=np.linalg.norm(B[:,:d],axis=1)
        left=np.c_[B,bn].T
        right=np.c_[target,targetnorm]

        def objective_a(x):
            aa=x.reshape(n,r)
            res=aa@B-target
            nr=aa@bn-targetnorm
            val=np.sum(res*(Hout@res))+np.sum(importance*nr**2)
            grad=2*Hout@res@B.T+2*(importance*nr)[:,None]*bn[None,:]
            if BETA:
                qv,qa,qb=quad_terms(B,aa)
                val+=BETA*qv
                grad+=BETA*qa
            return val,grad.ravel()
        opa=minimize(objective_a,A.ravel(),jac=True,method='L-BFGS-B',
                     bounds=[(0.,None)]*(n*r),
                     options={'maxiter':90,'ftol':1.e-11,'gtol':1.e-7,'maxcor':10})
        A=opa.x.reshape(n,r)

        opt=minimize(objective,B.ravel(),args=(A,),jac=True,method='L-BFGS-B',
                     bounds=bounds,options={'maxiter':55,'ftol':1.e-11,'gtol':1.e-7,
                                           'maxcor':10})
        B=opt.x.reshape(r,d+2)
    bn=np.linalg.norm(B[:,:d],axis=1)
    left=np.c_[B,bn].T
    # Keep the nonnegative class-weighted interpolation from the final alternating step.
    after=objective(B.ravel(),A)[0]
    qv,_,_=quad_terms(B,A)
    qrel=float(qv/np.sum(importance*targetnorm**2))
    print('  outer-product coefficient error',qrel,flush=True)
    LOG.setdefault('outer_product_errors',[]).append(qrel)

    residual=F-A@B[:,:d]
    plain=float(np.sum(importance[:,None]*residual**2)/np.sum(importance[:,None]*F**2))
    ne=float(np.sum(importance*(A@bn-targetnorm)**2)/np.sum(importance*targetnorm**2))
    me=float(np.sum(importance*(A@B[:,-1]-m)**2)/np.sum(importance*m*m))
    print('  refined coefficient objective',before,'->',after,
          '; relative weight/norm/center errors',plain,ne,me,flush=True)
    LOG.setdefault('refinement_diagnostics',[]).append(
        dict(n=n,r=r,before=before,after=after,weight_error=plain,norm_error=ne,center_error=me))
    return B[:,:d],B[:,d]/.25,B[:,d+1],A,plain,ids

# Backwards weight-path importance. Remove the class-common logit direction.
F2=Z['fc2_w']-Z['fc2_w'].mean(axis=0,keepdims=True)
F1=Z['fc1_w']
imp={}
imp[6]=.5*np.sum((F2@F1)**2,axis=0)+.5*(np.sum(F2*F2,axis=0)@(F1*F1))
imp[6]+=np.mean(imp[6])*(Z['attn_q']**2)/(np.mean(Z['attn_q']**2)+EPS)*.1
imp[6]/=np.mean(imp[6])
for l in range(6,1,-1):
    w=full(l).reshape(full(l).shape[0],full(l).shape[1],-1)
    R=gridmetric(POS[l],POS[l],ELL[l],*GRIDS[l])
    e=np.einsum('ois,st,oit->oi',w,R,w,optimize=True)
    imp[l-1]=imp[l]@e
    imp[l-1]/=np.mean(imp[l-1])

# Source weight-geometry metrics.
CS={0:np.array([[1.,.8,.7],[.8,1.,.85],[.7,.85,1.]])}
GS={}
for l in range(1,7):
    w=full(l).reshape(full(l).shape[0],full(l).shape[1],-1)
    Rp=gridmetric(POS[l],POS[l],ELL[l],*GRIDS[l])
    if l==1:
        d2=np.sum((POS[1][:,None]-POS[1][None,:])**2,axis=-1)
        Rp=sum(a*np.exp(-d2/(2*s*s)) for a,s in [(.1,.7),(.3,2.),(.6,5.)])
    C=CS[l-1]
    if l==4: C=C*1.25**2
    GS[l]=gram(w,C,Rp)
    if l<6: CS[l]=feature_metric(GS[l],MU[l],residual=(l==4))


# Class-sensitive quadratic forms, constructed exclusively from weight products.
u_h=np.sqrt(np.maximum(np.diag(GS[6]),EPS));u_h/=np.median(u_h)
vv=F1*u_h[None,:]
Kh=feature_metric(GS[6],u_h)
ss=np.sqrt(np.maximum(.5*np.sum(vv*vv,axis=1)+
                      .5*np.einsum('oi,ij,oj->o',F1,Kh,F1),1.e-16))
tt=(vv.sum(axis=1)+Z['fc1_b']/float(np.median(MU[5])))/ss
gg=.5*(1.+tt/np.sqrt(1.+tt*tt))
hh=F2@(gg[:,None]*F1)
HS={6:hh.T@hh}
HS[6]+=.3*np.diag(np.diag(HS[6]))
HS[6]*=128/np.trace(HS[6])
for ll in range(6,1,-1):
    ww=full(ll).reshape(full(ll).shape[0],full(ll).shape[1],-1)
    rr=gridmetric(POS[ll],POS[ll],ELL[ll],*GRIDS[ll])
    ww=ww@chol(rr)
    ho=.5*HS[ll]+.5*np.diag(np.diag(HS[ll]))
    hs=np.einsum('ois,op,pjs->ij',ww,ho,ww,optimize=True)
    hs+=.03*np.diag(np.diag(hs))
    HS[ll-1]=hs*(len(hs)/np.trace(hs))

def tensor_cross_full(a,b,C,R,H):
    return np.einsum('ois,op,ij,st,pjt->',a,H,C,R,b,optimize=True)

HG={i:.5*HS[i]+.5*np.diag(np.diag(HS[i])) for i in HS}
imp={i:np.diag(HS[i]).copy() for i in HS}
STATE={}
OUT={}
# Stem projected in the previous block; restore weighted row norms.
stem=AN['stem_full'].copy()
SM=AN['stem_metric']
stflat=stem.reshape(32,-1)
newnorm=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',stflat,SM,stflat),EPS))
oldnorm=np.sqrt(np.maximum(np.diag(GS[1]),EPS))
gain=np.clip(oldnorm/newnorm,.75,1.8)
stem*=gain[:,None,None,None]
stflat=stem.reshape(32,-1)
F=stflat@chol(SM)
Fs,bs,ms,A,err,ids=refine_channels(F,Z['conv1_b'],MU[1],imp[1],16,Hout=HG[1])
OUT['stem_w']=np.linalg.solve(chol(SM).T,Fs.T).T.reshape(16,3,3,3)
OUT['stem_b']=bs
mstudent=ms
Gcur=Fs@Fs.T
Cstudent=feature_metric(Gcur,mstudent)
LOG['stem']={'selected':ids.tolist(),'channel_weight_error':err,'gain_range':[float(gain.min()),float(gain.max())]}
print('stem',LOG['stem'],flush=True)

STATE['T1']=stem.reshape(32,3,9)
STATE['C1']=CS[0]
STATE['R1']=SM[:9,:9]
STATE['H1']=HG[1]
STATE['A1']=A.copy()
STATE['ms0']=np.zeros(3)
STATE['ms1']=mstudent.copy()
STATE['mt1']=MU[1].copy()
STATE['nt1']=np.linalg.norm(F,axis=1)
STATE['bt1']=Z['conv1_b'].copy()
STATE['p1']=OUT['stem_b'].copy()
STATE['ft1']=np.ones(9)


sizes={2:(32,16,2,32),3:(16,16,1,48),4:(16,8,2,96),5:(8,8,1,96),6:(8,4,2,128)}
for l in range(2,7):
    k=l-1
    base=full(l)
    w=base.reshape(base.shape[0],base.shape[1],-1)
    p=POS[l]
    Csource=CS[l-1]
    if l==4:
        # Replace max-pooling by an affine, centered pooling surrogate.
        # The 1.25 gain is fixed, not fitted to network behavior.
        p=ps(range(-2,4),range(-2,4))
        v=np.zeros((96,96,6,6))
        for y in range(3):
            for x in range(3):
                for dy in range(2):
                    for dx in range(2):
                        v[:,:,2*y+dy,2*x+dx]+=base[:,:,y,x]*(1.25/4.)
        w=v.reshape(96,96,-1)
    elif l==6:
        # Combine the final 2x2 reduction with the vertical kernel.
        p=ps(range(-3,5),[0,1])
        v=np.zeros((128,128,8,2))
        for y in range(7):
            for dy in range(2):
                for dx in range(2):
                    v[:,:,y+dy,dx]+=base[:,:,y,0]/4.
        w=v.reshape(128,128,-1)
    h,n,stride,channels=sizes[l]
    ell=ELL[l]*(2. if l==4 else 1.)
    R=gridmetric(p,p,ell,h,n,stride)
    Gsource=gram(w,Csource,R)
    if l==6:
        # The teacher rectifies before its final reduction.
        Gsource=GS[6]
    # Positive interpolation of the previous source channel axis.
    E=np.einsum('ois,ij->ojs',w,A,optimize=True)
    STATE[f'T{l}']=project(w,p,ell,h,n,stride)[0]
    STATE[f'C{l}']=Cstudent.copy()
    STATE[f'H{l}']=HG[l].copy()
    STATE[f'nt{l}']=np.sqrt(np.maximum(np.diag(Gsource),EPS))

    proj,G,R=project(E,p,ell,h,n,stride)
    P,D,losses=sep_factor(proj,Cstudent,G,imp[l],Hout=HG[l])
    approx=P[:,:,None]*D[None,:,:]
    Gapprox=gram(approx,Cstudent,G)
    gain=np.sqrt(np.maximum(np.diag(Gsource),EPS)/np.maximum(np.diag(Gapprox),EPS))
    gain=np.clip(gain,.65,2.)
    P*=gain[:,None]
    approx=P[:,:,None]*D[None,:,:]
    Gapprox=gram(approx,Cstudent,G)

    # Preserve affine constant terms using directions inferred from weights.
    if l==4:
        pre=Z['conv4_b']+(AN['finite_dc4']+np.eye(96))@AN['m3']
    else:
        pre=Z[f'conv{l}_b']+AN[f'finite_dc{l}']@AN[f'm{l-1}']
    ft=finite_vec(TP,h,n,stride)
    M=np.einsum('ois,s->oi',approx,ft)
    b=pre-M@mstudent
    if l<6:
        mout=MU[l]
    else:
        # A scale direction used only for the algebraic head contraction.
        scale=np.sqrt(np.maximum(np.diag(GS[6]),EPS))
        mout=np.median(MU[5])*scale/np.median(scale)
    H=Cstudent*(D@G@D.T)
    F=P@chol(H)
    Fs,bs,ms,A,ce,ids=refine_channels(F,b,mout,imp[l],channels,Hout=HG[l])
    Psmall=np.linalg.solve(chol(H).T,Fs.T).T
    small=Psmall[:,:,None]*D[None,:,:]
    Gsmall=gram(small,Cstudent,G)

    # Common finite-grid coefficient error for the two predetermined designs.
    Hfull=np.einsum('oi,ijs->ojs',A,small,optimize=True)
    Rss=gridmetric(p,p,ell,h,n,stride)
    Rtt=gridmetric(TP,TP,ell,h,n,stride)
    Rst=gridmetric(p,TP,ell,h,n,stride)
    srcnorm=tensor_cross(E,E,Cstudent,Rss,imp[l])
    crossnorm=tensor_cross(E,Hfull,Cstudent,Rst,imp[l])
    appnorm=tensor_cross(Hfull,Hfull,Cstudent,Rtt,imp[l])
    op_error=float((srcnorm+appnorm-2*crossnorm)/srcnorm)
    LOG.setdefault('finite_operator_errors',[]).append(op_error)

    hs=HS[l]
    ss=tensor_cross_full(E,E,Cstudent,Rss,hs)
    cr=tensor_cross_full(E,Hfull,Cstudent,Rst,hs)
    ap=tensor_cross_full(Hfull,Hfull,Cstudent,Rtt,hs)
    task_error=float((ss+ap-2*cr)/ss)
    LOG.setdefault('class_weighted_tensor_errors',[]).append(task_error)
    print('  downstream-weighted coefficient error',task_error,flush=True)

    print('  finite-grid tensor error',op_error,flush=True)

    OUT[f'dw{k}_w']=D.reshape(len(D),1,3,3)
    OUT[f'dw{k}_b']=np.zeros(len(D))
    OUT[f'pw{k}_w']=Psmall[:,:,None,None]
    OUT[f'pw{k}_b']=bs

    STATE[f'R{l}']=G.copy()
    STATE[f'A{l}']=A.copy()
    STATE[f'mt{l}']=mout.copy()
    STATE[f'ms{l}']=ms.copy()
    STATE[f'bt{l}']=pre.copy()
    STATE[f'ft{l}']=ft.copy()
    STATE[f'p{l}']=bs+np.einsum('ois,s,i->o',small,ft,mstudent)

    mstudent=ms
    Cstudent=feature_metric(Gsmall,mstudent,residual=(l==4))
    LOG[f'block{k}']={'source_stage':l,'selected':ids.tolist(),
                      'separable_weight_error':losses,'channel_weight_error':ce,
                      'row_norm_gain_quantiles':np.quantile(gain,[0,.25,.5,.75,1]).tolist()}
    print('block',k,'separable errors',losses,'channel error',ce,
          'norm gains',np.round(np.quantile(gain,[0,.5,1]),3),flush=True)

# Fixed coefficient-sign/norm contraction of the additional dense head.
# This is an algebraic design rule, not a fit to head outputs.
u=np.sqrt(np.maximum(np.diag(GS[6]),EPS));u/=np.median(u)
V=F1*u[None,:]
Kh=feature_metric(GS[6],u)
s=np.sqrt(np.maximum(.5*np.sum(V*V,axis=1)+
                     .5*np.einsum('oi,ij,oj->o',F1,Kh,F1),1.e-16))
scale=float(np.median(MU[5]))
t=(V.sum(axis=1)+Z['fc1_b']/scale)/s
gate=.5*(1.+t/np.sqrt(1.+t*t))
offset=.5*scale*s/np.sqrt(1.+t*t)
OUT['fc_w']=Z['fc2_w']@(gate[:,None]*F1)
OUT['fc_b']=Z['fc2_b']+Z['fc2_w']@(gate*Z['fc1_b']+offset)
OUT={k:np.asarray(v,dtype=np.float64) for k,v in OUT.items()}
assert sum(a.size for a in OUT.values())==33436
assert all(np.isfinite(a).all() for a in OUT.values())
np.savez('/work/joint_initial.npz',**OUT)
np.savez('/work/joint_initial_copy.npz',**OUT)
LOG['head_gate_quantiles']=np.quantile(gate,[0,.1,.5,.9,1]).tolist()
with open('/work/joint_initial_log.json','w') as f: json.dump(LOG,f,indent=2)
print('Saved',len(OUT),'arrays;',sum(a.size for a in OUT.values()),'float64 parameters.')
print('Head gate quantiles',LOG['head_gate_quantiles'])

np.savez('/work/joint_weight_state.npz',**STATE)
