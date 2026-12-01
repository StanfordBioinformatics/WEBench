# WHY: Assemble and save the analytic camera-adapted network; integrate scalar optical correction coefficients, fold them through the weight tensors, and verify sizes/ranges locally.
src=r'''
import numpy as np
from scipy.special import roots_jacobi,ndtr
import metric as m,first as f,detail as d,spline as spl,exposure as e,cones,redistribute as rd
def curve_terms(c,wp,tsh,tneg,tpos,thi):
    # Integrals of scalar camera equations and their affine residuals on a photo-intensity coordinate.
    # These are camera-only basis coefficients (not computed from any network examples).
    row=m.cmix.sum(axis=1); R=m.cmix@m.Sbb[:,7,:,7]@m.cmix.T
    ml=.5+(m.cmix@m.mu)/(4*row);vl=R[1,1]/(16*row[1]**2)
    beta=ml[1]*(1-ml[1])/vl-1
    x,wgt=roots_jacobi(192,beta*(1-ml[1])-1,beta*ml[1]-1)
    L=(x+1)/2;wgt=wgt/wgt.sum()
    der,var,s=e.lightlaw(L);t=s[:,1]
    warm=(ml-ml[1])/(ml[1]*(1-ml[1])-vl)
    r=2*row*(2*(L[:,None]+np.outer(L*(1-L),warm))-1)
    basis=np.stack([np.ones_like(t),np.maximum(0,tneg-t),np.maximum(0,t-tpos),np.maximum(0,tsh-t),np.maximum(0,t-thi)])
    dual=np.linalg.solve((basis*wgt)@basis.T,basis*wgt)
    sectors=np.array([0,.105,.265,.445,.65,.84,1.])
    psi=np.stack([np.interp(L,sectors,b) for b in np.eye(len(sectors))])
    H0=dual@psi.T;Hr=np.einsum('kn,ln,nc->klc',dual,psi,r);Hs=np.einsum('kn,ln,nc->klc',dual,psi,s)
    wsec=psi*wgt; wsec/=wsec.sum(axis=1,keepdims=True)
    # Sector means of camera residuals for the gate transport direction; the mean-value slope of
    # a rectifier falls between the slopes at the ends of a bias displacement.
    k,a,nl,nv=c['params']; D=wp.reshape(32,3,15).sum(axis=-1)
    dh=a[:,None,:]+k[:,None,:]*(wsec@r)[None,:,:]-(wsec@s)[None,:,:]
    disp=np.einsum('jc,jlc->jl',D,dh)/c['n0'][:,None]
    rho=c['align'];q=(sectors-ml[1])/np.sqrt(vl)
    # Angular gate weights (softened near either extreme, since the colour prior is only approximate).
    cent=m.b+(m.w.reshape(32,3,15)@m.valid)@m.mu
    gate=.028+.944*ndtr((np.outer(rho,q)+cent[:,None]/c['n0'][:,None]-.40*np.clip(disp,-2.5,2.5))/np.sqrt(1.17-rho**2)[:,None])
    tt=(np.einsum('kl,jl,jc->jkc',H0,gate,a)
        +np.einsum('klc,jl,jc->jkc',Hr,gate,k)
        -np.einsum('klc,jl->jkc',Hs,gate))
    K=np.einsum('jkc,jcp->jkp',tt,wp.reshape(32,3,15))
    # Detail-envelope coefficients: Jacobian/noise metric lengths, not responses on test patterns.
    prof=e.dprofile(L);prof/=wgt@prof
    wt=wp.reshape(32,3,15)
    Q=np.einsum('jcp,cpdq,jdq->jcd',wt,c['Ym'],wt)
    W=m.w.reshape(32,45)
    n0=np.sqrt(np.einsum('ja,ab,jb->j',W,f.fl(c['D'][0,0]),W))
    n1sq=np.einsum('jcd,ic,id->ji',Q,der,der)*prof+((wt**2)@m.valid)@(der**2*var).T
    delta=n0[:,None]*np.sqrt(prof)-np.sqrt(np.maximum(n1sq,0))
    delta-=(delta@wgt)[:,None]
    tex=(delta@dual.T)*(.32*np.minimum(1,n0/c['n0'])**1.4)[:,None]
    return K,tex,gate
def make(W):
    M=m.setup(W,False)
    c=e.build(W,M,.78,.32);wp,bp,g=d.finish1(c)
    V=rd.adjust(W,M,c,wp)
    donors=(30,4)
    I,A,th,err=cones.maps(W,M,wp,bp,donors)
    # Use genuine ReLU slots for the outer knots; existing co-directed slots for the inner ramps.
    tsh,thi=e.lightlaw(np.array([.16,.76]))[2][:,1]
    tneg,tpos=th
    K,tex,gate=curve_terms(c,wp,tsh,tneg,tpos,thi)
    sy=d.rampvectors([(tneg,-1),(tpos,1),(tsh,-1),(thi,1)])
    # Approximate each pixel-coordinate correction on the stride-two lattice.
    # Strongest term is the DC colour correction. Slightly damp transport, since gates are not known.
    damp=.90
    Q=np.einsum('jkp,puv->jkuv',damp*K[:,1:],spl.splats())
    Q[:,:,1,1]+=.86*tex[:,1:]
    mask=spl.conv2mask()
    dconst=damp*(K[:,0]@m.valid)+.86*tex[:,0]
    WC=spl.compose(V,Q)
    Wnew=spl.compose(V,I)+spl.compose(WC,A)
    Bnew=W['conv2_b']+np.einsum('ojyx,yx,j->o',V,mask,dconst)
    # Small centering term for the norm surplus of a cone combination of nonparallel
    # co-directed filter tensors, compared with the single filter it replaces.
    G=d.gramcam(W)
    def mass(vec):
        mean=vec@G[:,-1]
        length=np.sqrt(np.sum((vec@G)*vec,axis=1))
        return .5*mean+.34*length
    P=np.c_[wp,bp]; ms=mass(P)
    off=(I.sum(axis=(-2,-1))@ms-ms)
    Bnew-=.80*np.einsum('ojyx,yx,j->o',V,mask,off)
    errRamp=(A[:2].sum(axis=(-2,-1))@ms-mass(sy[:2]))
    Bnew-=.80*np.einsum('okyx,yx,k->o',WC[:,:2],mask,errRamp)
    for ii,j in enumerate(donors):P[j]=sy[ii+2]
    out={key:np.array(arr,dtype=np.float64) for key,arr in W.items() if not key.startswith('cam_')}
    out['conv1_w']=P[:,:45].reshape(32,3,3,5).copy()
    out['conv1_b']=P[:,45].copy()
    out['conv2_w']=Wnew.copy()
    out['conv2_b']=Bnew.copy()
    print('ramp thresholds',tsh,tneg,tpos,thi,'cone errors',np.round(err,3))
    print('largest |first weight|, |second weight|',abs(out['conv1_w']).max(),abs(Wnew).max())
    print('conv2 bias change rms',np.mean((Bnew-W['conv2_b'])**2)**.5)
    return out
'''
open('/work/design.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import design
out=design.make(W)
assert len(out)==17
for k,a in out.items():
    assert a.dtype==np.float64 and a.shape==W[k].shape and np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
np.savez('/work/answer.npz',**out)
print('saved /work/answer.npz',sum(a.size for a in out.values()),'parameters')
