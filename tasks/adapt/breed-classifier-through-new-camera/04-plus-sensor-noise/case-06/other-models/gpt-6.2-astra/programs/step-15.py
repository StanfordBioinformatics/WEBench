# WHY: Refine finite-support inverse filtering with separate smooth-field and detail metrics, integrating the camera's differential transfer for the latter.
src=r'''
import numpy as np
from scipy.linalg import solve
from scipy.special import roots_jacobi
import metric as m,first as f,detail as d,spline as spl
def lightlaw(L):
    row=m.cmix.sum(axis=1); R=m.cmix@m.Sbb[:,7,:,7]@m.cmix.T
    ml=.5+m.cmix@m.mu/(4*row); vl=R[1,1]/(16*row[1]**2)
    warm=(ml-ml[1])/(ml[1]*(1-ml[1])-vl)
    r=2*row*(2*(L[:,None]+np.outer(L*(1-L),warm))-1)
    cv=np.diag(R)-R[:,1]**2/R[1,1]
    var=16*(m.noise[0]**2+m.noise[1]**2*(.5+r*.25))
    extra=np.outer(L*(1-L)/(ml[1]*(1-ml[1])-vl),cv)
    der=m.gamma*(1+r/2)**(m.gamma-1)
    s=2*((1+r/2)**m.gamma-1)+.25*der*(m.gamma-1)/(1+r/2)*(var+extra)
    return der,var,s
def nodes(shift=0.):
    row=m.cmix.sum(axis=1);R=m.cmix@m.Sbb[:,7,:,7]@m.cmix.T
    ml=.5+(m.cmix@m.mu)[1]/(4*row[1]);vl=R[1,1]/(16*row[1]**2)
    ml+=.8*np.sqrt(vl)*shift; vl*=1-(.70*shift)**2
    beta=ml*(1-ml)/vl-1.
    x,wgt=roots_jacobi(96,beta*(1-ml)-1,beta*ml-1)
    return (x+1)/2,wgt/wgt.sum()
def dprofile(L):
    # Assumed conditional detail power: reduced near either bound of photographic intensity.
    return np.maximum(.03,4*L*(1-L))**.80
def build(W,M,sub=.78,ncov=.32):
    orig=f.build(W,sub,ncov,False)
    wp=orig['wp'].copy(); bp=orig['bp'].copy(); k,a,nl,nv=orig['params']
    D=m.spatcov(M*(1.-np.exp(-(m.F/.082)**2)))
    X=f.mixS(D[0,1],B=m.cmix);Y=f.mixS(D[1,1],m.cmix,m.cmix)
    newsk=[]
    for j in range(32):
        # on the smoothly varying component use the affine colour response from the scalar beta-domain calculation;
        # replace the detail part of the covariance by the brightness-averaged detail Jacobian metric.
        L,wgt=nodes(orig['align'][j]*sub)
        der,_,_=lightlaw(L)
        wg=wgt*dprofile(L);wg/=wg.sum()
        # Mix in the secant model for edges that span a range of brightness rather than a small differential.
        frac=.78
        Ed=wg@der; Edd=der.T@(der*wg[:,None])
        xy0,yy0=orig['sk'][j]
        xy=xy0+frac*f.fl(X*(Ed-k[j])[None,None,:,None])
        yy=yy0+frac*f.fl(Y*(Edd-np.outer(k[j],k[j]))[:,None,:,None])
        wi=m.w[j].reshape(45)
        wp[j]=solve(yy,xy.T@wi,assume_a='pos')
        bp[j]=m.b[j]+wi@np.outer(m.mu,m.valid).ravel()-wp[j]@np.outer(orig['muys'][j],m.valid).ravel()
        newsk.append((xy,yy))
    c={**orig,'wp':wp,'bp':bp,'sk':newsk,'D':D,'Ym':Y}
    return c
def texture(c,wp,knots):
    # Compute corrections from differences of detail-kernel norms over the camera Jacobian domain.
    # All Q's are inner products of weights, and no image or activation is used.
    L,wgt=nodes()
    prof=dprofile(L);prof/=wgt@prof
    der,var,s=lightlaw(L)
    k,a,nl,nv=c['params']
    wt=wp.reshape(32,3,15)
    Q=np.einsum('jcp,cpdq,jdq->jcd',wt,c['Ym'],wt)
    W=m.w.reshape(32,45)
    e0=np.einsum('ja,ab,jb->j',W,f.fl(c['D'][0,0]),W)
    n0=np.sqrt(e0)
    target=n0[:,None]*np.sqrt(prof)
    noise=(wt**2)@m.valid
    v1=np.einsum('jcd,ic,id->ji',Q,der,der)*prof
    v1+=noise@(der**2*var).T
    delta=target-np.sqrt(np.maximum(v1,0))
    # High-frequency contribution to rectified magnitude: half-wave share of an unsigned response.
    # Attenuate this norm-based correction in filters dominated by their smooth component,
    # and remove its unconditional component since the base kernels have already been norm-balanced.
    delta-=(delta@wgt)[:,None]
    share=(np.minimum(n0/c['n0'],1.))**1.40
    delta*=.32*share[:,None]
    t=s[:,1]; ta,t0=knots[:2]
    basis=np.stack([np.ones_like(t),np.maximum(0,t0-t),np.maximum(0,t-t0),np.maximum(0,ta-t)]
                   +([np.maximum(0,t-knots[2])] if len(knots)>2 else []))
    dual=np.linalg.solve((basis*wgt)@basis.T,basis*wgt)
    C=delta@dual.T
    return C,n0/c['n0']
'''
open('/work/exposure.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,exposure as e
M=m.setup(W,False); c=e.build(W,M);wp,bp,g=d.finish1(c)
C,share=e.texture(c,wp,s.gamma_splines(False)[0])
print('detail metric square-root fractions',share.round(2))
print('exposure-detail norm correction coefficients',C.round(2))
print('detail gains and noise thresholds\n',g[[0,2]].round(2))
