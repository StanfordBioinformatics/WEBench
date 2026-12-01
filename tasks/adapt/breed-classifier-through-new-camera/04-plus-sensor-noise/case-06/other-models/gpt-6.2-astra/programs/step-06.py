# WHY: Implement a regularized finite-support inverse on filter tensors, and inspect weight-space recovery factors, including the gamma linearization and its residual.
src=r'''
import numpy as np
import metric as m
from scipy.special import roots_jacobi
from scipy.linalg import solve
def mixS(C,A=None,B=None):
    if A is not None: C=np.einsum('ec,cpdq->epdq',A,C)
    if B is not None: C=np.einsum('fd,cpdq->cpfq',B,C)
    return C
def padcov(a,b):
    return np.einsum('c,d,pq->cpdq',a,b,m.maskC)
def fl(C):
    return C.reshape(45,45)
def build(W, sub=0., ncov=1., report=True):
    w=m.w.reshape(32,45); mu=m.mu; mix=m.cmix; gamma=m.gamma
    rr=mixS(m.Sbb,mix,mix)
    var=np.diag(rr[:,7,:,7]); uvar=m.Sbb[:,7,:,7]
    ldir=m.U[0]
    lvar=ldir@uvar@ldir
    lnorm=np.sqrt(lvar)
    Sx=m.Sxx+padcov(mu,mu)
    n0=np.sqrt(np.sum((w@fl(Sx))*w,axis=1))
    # Weight alignment with a local luminance direction under the same metric.
    align=w@(m.Sxb[:,:,:,7]@ldir).reshape(45)/(n0*lnorm)
    align=np.clip(align,-1,1)
    rmu0=mix@mu
    klist=[];alist=[];rlist=[];nlist=[];qlist=[]
    def gamparam(subdirs):
        muk=mu+sub*(.80*(uvar@ldir)/lnorm)*subdirs
        rmuk=mix@muk
        corrs=mix@(uvar@ldir)/lnorm/np.sqrt(var)
        condvar=var*(1-(.70*sub*subdirs*corrs)**2)
        row=mix.sum(axis=1)
        meanL=.5+.25*rmuk/row
        varL=condvar/(16.*row**2)
        # Beta marginal on the exact range of the pre-response intensity.
        Nbeta=np.maximum(meanL*(1-meanL)/varL-1,.3)
        K=[]; A=[]; NL=[]; VN=[]; QS=[]
        for c in range(3):
            x,wgt=roots_jacobi(48,(1-meanL[c])*Nbeta[c]-1,meanL[c]*Nbeta[c]-1)
            wgt=wgt/wgt.sum(); r=2*row[c]*x
            g=gamma[c]; u=.5+.25*r
            nv=16*(m.noise[0]**2+m.noise[1]**2*u)
            f=2*((1+r/2)**g-1)
            # mean-response correction for sensor noise (second-order delta method)
            d1=g*(1+r/2)**(g-1)
            d2=g*(g-1)/2*(1+r/2)**(g-2)
            f+=.5*d2*nv
            k=wgt@((r-rmuk[c])*f)/(wgt@(r-rmuk[c])**2) if False else (wgt@((r-rmuk[c])*f))/(wgt@((r-rmuk[c])**2))
            a=wgt@f-k*rmuk[c]
            K.append(k); A.append(a)
            NL.append(np.sqrt(wgt@((f-a-k*r)**2))); VN.append(wgt@(d1**2*nv))
            QS.append(wgt@(d1**2)/(wgt@d1)**2)
        return np.array(K),np.array(A),np.array(NL),np.array(VN),muk,QS
    for i in range(32):
        k,a,nl,vn,muk,qs=gamparam(align[i])
        klist.append(k);alist.append(a);rlist.append(nl);nlist.append(vn);qlist.append(qs)
    # Normalized covariance shape for the quadratic part of response curvature.
    rrho=rr/np.maximum(1.e-6,m.pp)[None,:,None,:]/np.sqrt(var[:,None,None,None]*var[None,None,:,None])
    ee=rrho**2*m.pp[None,:,None,:]
    Wp=[]; Bp=[]; ny=[]; re=[]; Sk=[]; cmus=[]
    for i in range(32):
        k,a,nl,vn=[z[i] for z in (klist,alist,rlist,nlist)]
        T=k[:,None]*mix
        ym=a+k*rmu0
        # Camera-colour/blur kernel inner products, including intercepts at the border and noise regularization.
        Sxy=fl(mixS(m.Sxb,B=T)+padcov(mu,ym))
        Syy=fl(mixS(m.Sbb,T,T)+padcov(ym,ym)+ncov*ee*nl[:,None,None,None]*nl[None,None,:,None])+np.diag(np.outer(vn,m.valid).ravel())
        wp=solve(Syy,Sxy.T@w[i],assume_a='pos')
        bias=m.b[i]+w[i]@np.outer(mu,m.valid).ravel()-wp@np.outer(ym,m.valid).ravel()
        Wp.append(wp);Bp.append(bias);ny.append(np.sqrt(wp@Syy@wp)); re.append(wp@Sxy.T@w[i]/ny[-1]/n0[i])
        Sk.append((Sxy,Syy)); cmus.append(ym)
    if report:
        print('aligned luminance',align.round(2))
        print('unconditional gamma quantities',gamparam(0))
        print('raw weight-metric recoveries',np.round(re,3))
        print('rms recoveries',np.mean(np.array(re)**2)**.5)
        print('norms before and after',np.round(np.c_[n0,ny],2).T)
    return dict(wp=np.array(Wp),bp=np.array(Bp),ny=np.array(ny),n0=n0,align=align,sk=Sk,muys=cmus,params=(np.array(klist),np.array(alist),np.array(rlist),np.array(nlist)))
'''
open('/work/first.py','w').write(src)
import sys; sys.path.insert(0,'/work')
import metric as m, first as f
m.setup(W,False)
c=f.build(W,sub=.65)
