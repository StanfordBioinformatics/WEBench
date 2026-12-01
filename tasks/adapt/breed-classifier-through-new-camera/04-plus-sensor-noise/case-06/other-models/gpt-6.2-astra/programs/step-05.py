# WHY: Construct spatial weight metrics from stationary power spectra, using exact mask/blur displacement counts for the specified borders; infer scales by folded weight norms.
import numpy as np, textwrap
src=r'''
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi
def init(W):
    global w,b,d,mu,sy,sx,Sxx,Sxb,Sbb,pad,valid,pp,DD,N,F,chol,Fto,ato,maskC,U,T,colour,cmix,noise,gamma,bd,T0
    w=W['conv1_w']; b=W['conv1_b']; d=w.sum(axis=(2,3)); bd=W['cam_blur']
    cmix=W['cam_gain']*W['cam_mix']; noise=W['cam_noise']; gamma=W['cam_gamma']
    hsize=64; N=64; f=np.fft.fftfreq(N); F=(f[:,None]**2+f**2)**.5
    def ax(kw,b1,b2):
        offs=np.arange(-(kw//2),kw//2+1)
        def disp(blur):
            if blur: return list(zip(np.arange(-5,6),bd))
            return [(0,1.)]
        def rpos(i):
            return np.minimum(i%(2*hsize-2),(-i)%(2*hsize-2))
        V=np.zeros((kw,kw,N))
        for u,a in enumerate(offs):
            for v,b in enumerate(offs):
                p=np.arange(0,hsize,2)
                q=p[(p+a>=0)&(p+a<hsize)&(p+b>=0)&(p+b<hsize)]
                for i,x in disp(b1):
                    for j,y in disp(b2):
                        delta=(rpos(q+a+i)-rpos(q+b+j))%N
                        V[u,v]+=np.bincount(delta,minlength=N) * (x*y/len(p))
        return V
    DD={}
    for k in [(False,False),(False,True),(True,True)]:
        # Store the displacement linear operators on every channel-pair autocovariance.
        ay=ax(3,*k); axx=ax(5,*k);
        DD[k]=np.einsum('abi,efj->aebfij',ay,axx).reshape(15*15,N*N)
    pp=DD[0,0].sum(axis=1).reshape(15,15)
    valid=np.diag(pp)
    maskC=pp-np.outer(valid,valid)
    dv=(w.reshape(32,3,15)@valid)
    coeff=np.linalg.lstsq(np.c_[dv,np.ones(32)],-b,rcond=None)[0]
    mu=coeff[:3]
    U=np.array([[.299,.587,.114],[1.,-1,0],[0.,-1,1.]])
    T=np.linalg.inv(U)
    # Convert squared weight norms with each colour factor to inner products on the metric's spectrum.
    wu=np.einsum('ocp,ci->oip',w.reshape(32,3,15),T)
    prod=np.einsum('ois,ojt->oijst',wu,wu)
    Fto=np.fft.fft2((prod.reshape(-1,225)@DD[0,0]).reshape(32,3,3,N,N),axes=(-2,-1)).real/N**2
    Q=w.reshape(32,3,15).transpose(0,2,1)@mu
    ato=np.einsum('os,st,ot->o',Q,maskC,Q)
    T0=None
def parts(x):
    # Logarithmic isotropic spectra in luminance and two colour difference coordinates.
    alpha=np.r_[x[0], x[0]+x[1],x[0]+x[1]]
    P=(F**2+np.exp(x[2:5])[:,None,None]**2)**(-alpha[:,None,None]/2)
    P*=np.exp(-(x[5]+np.array([0,x[6],x[6]]))[:,None,None]*F**2)
    P/=P.mean(axis=(1,2))[:,None,None]
    S=np.array([[1,x[10],x[11]],[x[10],1,x[12]],[x[11],x[12],1.]])*np.exp(x[7:10,None]+x[None,7:10])
    return np.sqrt(P),S
def get_metric(report=True):
    def norms(x):
        P,S=parts(x)
        return np.maximum(np.einsum('oijxy,ixy,jxy,ij->o',Fto,P,P,S,optimize=True)+ato,1.e-8)**.5
    # Limit the spectrum to plausible natural-image fall-off, prefer slightly smoother chroma;
    # regularize the least identifiable spectrum parameters.
    x0=np.r_[2.4,.35,np.log([.018,.018,.018]),3.,1.,np.log([1.08,.35,.35]),0.,-.1,-.15]
    def res(x):
        return np.r_[np.log(norms(x)),(x-x0)*[.09,.085,.035,.035,.035,.014,.02,.03,.03,.03,.095,.095,.095]]
    x=least_squares(res,x0,bounds=([1, -.4,*np.log([.004]*3),-1.,-2.,-1.,-3.,-3.,-.7,-.7,-.7],
                                    [3.8,1.5,*np.log([.07]*3),16.,10.,.65,.5,.5,.7,.7,.7])).x
    P,S=parts(x)
    if report:
        print('mean in standardized space',mu,'spectrum parameters',x)
        print('metric norms',norms(x).round(3))
        print('channel variances',np.einsum('ci,ixy,ij,jxy,cj->c',T,P,S,P,T)/N**2)
    return np.einsum('ci,ixy,ij,jxy,dj->cdxy',T,P,S,P,T,optimize=True)
def spatcov(PSD):
    C=np.fft.ifft2(PSD,axes=(-2,-1)).real
    CC={k:(C.reshape(-1,N*N)@v.T).reshape(3,3,15,15).transpose(0,2,1,3) for k,v in DD.items()}
    return CC
def setup(W,report=True):
    init(W)
    global Sxx,Sxb,Sbb,colour
    M=get_metric(report)
    CC=spatcov(M)
    Sxx=CC[0,0]; Sxb=CC[0,1]; Sbb=CC[1,1]; colour=M.mean(axis=(2,3))
    return M
'''
open('/work/metric.py','w').write(src)
import sys; sys.path.insert(0,'/work')
import metric
M=metric.setup(W)
print('Sbb center-channel covariance',metric.Sbb[:,7,:,7])
