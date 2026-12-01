# WHY: Compute camera-only piecewise-linear basis coefficients and fold their filter-tensor corrections through conv2. Inspect tensor magnitudes, not network behavior.
src=r'''
import numpy as np
from scipy.special import roots_jacobi,ndtr
import metric as m, first as f, detail as d
def gamma_splines(has_bright):
    # Project scalar factors {1, r_c(t), s_c(t)} of the camera on linear finite elements in a smoothed
    # green intensity coordinate t, separately for 5 fixed sectors of the luminance range.
    mix=m.cmix; row=mix.sum(axis=1); rr=mix@m.Sbb[:,7,:,7]@mix.T
    rmu=mix@m.mu; ml=.5+rmu*.25/row; vl=rr[1,1]/(16*row[1]**2)
    beta=ml[1]*(1-ml[1])/vl-1
    x,wgt=roots_jacobi(192,beta*(1-ml[1])-1,beta*ml[1]-1)
    wgt/=wgt.sum();L=(x+1)/2
    def rs(L):
        warm=(ml-ml[1])/(ml[1]*(1-ml[1])-vl)
        r=(2*(L[:,None]+np.outer(L*(1-L),warm))-1)*(2*row)
        sr=m.gamma; rp=1+r/2
        var=16*(m.noise[0]**2+m.noise[1]**2*(.5+r*.25))
        # Width of the chromatic directions transverse to the intensity axis.
        cv=np.diag(rr)-rr[:,1]**2/rr[1,1]
        var+=np.outer(L*(1-L)/(ml[1]*(1-ml[1])-vl),cv)
        s=2*(rp**sr-1)+.25*sr*(sr-1)*rp**(sr-2)*var
        return r,s
    r,s=rs(L)
    knots=[.16,.445]+([.76] if has_bright else [])
    thresholds=rs(np.array(knots))[1][:,1]
    t=s[:,1]; ta,t0=thresholds[:2]
    rows=[np.ones_like(t),np.maximum(0,t0-t),np.maximum(0,t-t0),np.maximum(0,ta-t)]
    if has_bright: rows.append(np.maximum(0,t-thresholds[-1]))
    basis=np.stack(rows)
    sectors=np.array([0,.19,.445,.72,1.])
    psi=np.stack([np.interp(L,sectors,b) for b in np.eye(5)])
    BB=(basis*wgt)@basis.T
    dual=np.linalg.solve(BB,basis*wgt)
    H0=dual@psi.T
    Hr=np.einsum('kn,ln,nc->klc',dual,psi,r)
    Hs=np.einsum('kn,ln,nc->klc',dual,psi,s)
    return thresholds,(H0,Hr,Hs)
def splats():
    I=np.arange(-1,2)
    def vec(arr):return np.maximum(0,1-np.abs(I-arr[:,None]/2))
    return np.einsum('yv,xh->yxvh',vec(I),vec(np.arange(-2,3))).reshape(15,3,3)
def compose(G,K):
    # Correlation composition of a bank of 5x3 conv2 weights G with a bank of 3x3 corrections at feature stride K.
    # Fold the extensions onto the nearest tap, preserving the DC transfer of the full composition.
    o,_,ny,nx=G.shape
    T=np.einsum('ojyx,jkuv->okyxuv',G,K)
    C=np.zeros((o,K.shape[1],ny,nx))
    for y in range(ny):
        for x in range(nx):
            for u in range(3):
                for v in range(3):
                    C[:,:,max(0,min(ny-1,y+u-1)),max(0,min(nx-1,x+v-1))]+=T[:,:,y,x,u,v]
    return C
def conv2mask():
    # Fraction of valid tap uses at the second layer
    return np.outer([np.mean((np.arange(0,32,2)+i>=0)&(np.arange(0,32,2)+i<32)) for i in range(-2,3)],
                    [np.mean((np.arange(0,32,2)+i>=0)&(np.arange(0,32,2)+i<32)) for i in range(-1,2)])
def build2(W,c,wp,bp,G,donors=(30,),factor=.90,report=True):
    has_bright=len(donors)==2
    thresh,H=gamma_splines(has_bright)
    # Five weight-space gate factors: central half, angularly attenuated shadow and highlight sides.
    rho=c['align']
    sec=np.array([-1.55,-.90,0.,.90,1.62])
    gates=.035+.93*ndtr(np.outer(rho/np.sqrt(1.17-rho**2),sec)-.06)
    k,a,_,_=c['params']
    tt=(np.einsum('kl,jl,jc->jkc',H[0],gates,a)
        +np.einsum('klc,jl,jc->jkc',H[1],gates,k)
        -np.einsum('klc,jl->jkc',H[2],gates))
    K=np.einsum('jkc,jcp->jkp',tt,wp.reshape(32,3,15))
    # DC (constant) correction and spatially splatted intensities, as kernel tensor operations.
    W2=W['conv2_w']; B2=W['conv2_b']
    scorr=np.einsum('jkp,puv->jkuv',K[:,1:],splats())
    Bdiff=np.einsum('ojyx,yx,jp,p->o',W2,conv2mask(),K[:,0],m.valid)
    Wcorr=compose(W2,scorr)
    V=np.c_[wp,bp]
    keep=[i for i in range(32) if i not in donors]
    # First reassigned filter is the shadow ramp; preserve original affine directions by a cone substitution.
    Orig=np.eye(32)
    for j in donors:
        Orig[j],_,_=d.nnweights(V,V[j],keep,G)
    P=np.einsum('ojyx,ji->oiyx',W2,Orig)
    Y=V.copy()
    ta,t0=thresh[:2]; sy=d.rampvectors([(t0,-1),(t0,1),(ta,-1)]+([(thresh[2],1)] if has_bright else []))
    Ra=np.zeros((len(sy),32))
    for k in range(2):Ra[k],_,_=d.nnweights(V,sy[k],keep,G,ang=.75,lam=.10)
    for k,j in enumerate(donors):
        Y[j]=sy[2+k]
        Ra[2+k,j]=1.
    Ad=np.einsum('obyx,bi->oiyx',Wcorr,Ra)*factor
    if report:
        print('ramp thresholds',thresh)
        print('spline corrections on filter DC, coefficients [constant, dark0, bright0, darktail, optional brighttail]')
        print(K.sum(axis=-1).round(2))
        print('additional conv2 bias rms, change relative to conv2 filter norms',np.mean(Bdiff**2)**.5, np.linalg.norm(Ad[:,keep])/np.linalg.norm(W2[:,keep]))
        print('ramp representation and donor compensation',Ra.round(2),Orig[list(donors)].round(2))
    return Y,P+Ad,B2+factor*Bdiff
'''
open('/work/spline.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s
m.setup(W,False); c=f.build(W,.78,.34,False); wp,bp,g=d.finish1(c)
Y,p,b=s.build2(W,c,wp,bp,d.gramcam(W))
