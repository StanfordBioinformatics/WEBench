# WHY: Construct rank-32 approximations by weighted matrix SVD only.
# Decoder Gaussian-kernel moments define weight-derived PSD metrics;
# calibration enters only through its mean and covariance. No individual
# network input, hidden activation, or output is computed.
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh, svd
from numpy.polynomial.legendre import leggauss
import json

S=np.load('/work/source_arrays.npz')
A,b,M,L=[S[k] for k in ['W','b','M','L']]
D1,e1,D2,e2=[S[k] for k in ['D1','e1','D2','e2']]
X=S['X_cal']
mc=X.mean(0)
Cc=(X-mc).T@(X-mc)/len(X)

def bivprob(t, corr, nq=96):
    # Gaussian orthant probability as an analytic function of a Gram matrix.
    q,w=leggauss(nq)
    ang=np.arcsin(np.clip(corr,-1,1))
    out=ndtr(t)[:,None]*ndtr(t)[None,:]
    aa=t[:,None]**2+t[None,:]**2
    ab=t[:,None]*t[None,:]
    integ=np.zeros_like(corr)
    for qi,wi in zip(q,w):
        th=ang*(qi+1)/2
        co2=np.maximum(np.cos(th)**2,1e-30)
        integ+=wi*np.exp(-np.maximum(aa-2*np.sin(th)*ab,0)/(2*co2))
    out+=ang*integ/(4*np.pi)
    np.fill_diagonal(out,ndtr(t))
    return (out+out.T)/2

# Bias-aware rectifier kernel applied solely to the decoder weight Gram matrix.
gram=D1@D1.T
sd=np.sqrt(np.diag(gram))
rho=np.clip(gram/np.outer(sd,sd),-1,1)
t=e1/sd
p=ndtr(t)
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
P=bivprob(t,rho)
sr=np.sqrt(np.maximum(1-rho*rho,1e-14))
cond=(t[None,:]-rho*t[:,None])/sr
T=(np.outer(e1,e1)+gram)*P
T+=np.outer(sd*phi,e1)*ndtr(cond)
T+=np.outer(e1,sd*phi)*ndtr(cond.T)
T+=np.outer(sd,sd)*sr*phi[:,None]*np.exp(-cond**2/2)/np.sqrt(2*np.pi)
np.fill_diagonal(T,(sd*sd+e1*e1)*p+e1*sd*phi)
kmean=sd*phi+e1*p
K=(T-np.outer(kmean,kmean))
K=(K+K.T)/2
print("Decoder kernel min eigenvalue:",np.linalg.eigvalsh(K)[0])
Cw=D2@K@D2.T
Cw=(Cw+Cw.T)/2
mw=D2@kmean+e2
print("Weight-derived mean metric:\n",np.round(mw.reshape(8,8),3))
print("Weight-derived covariance diagonal:\n",np.round(np.diag(Cw).reshape(8,8),4))
print("Covariance traces, decoder and calibration:",np.trace(Cw),np.trace(Cc))
print("Decoder covariance eigenvalues:",np.round(np.linalg.eigvalsh(Cw)[::-1],5))
print("Decoder/calibration mean distance:",np.linalg.norm(mw-mc))

# Fixed covariance shrinkages, not chosen from behavioral measurements.
floor=1e-5*np.eye(64)
residual=np.diag(.20*np.maximum(np.diag(Cw),0)+.002*np.sum(D2*D2,axis=1))
mb=.75*mw+.25*mc
covs={
    'decoder': Cw+residual+floor,
    'blend': .75*Cw+.25*Cc+residual+floor,
    'pixel': .25*Cw+np.diag(.75*np.diag(Cw)+.25*np.diag(Cc))+residual+floor,
}
means={'decoder':mw,'blend':mb,'pixel':mb}
H=M.T@M+L.T@L
hd=np.diag(np.diag(H))

def sqrt_psd(C):
    ev,Q=eigh((C+C.T)/2)
    ev=np.maximum(ev,1e-12*max(ev.max(),1))
    return (Q*np.sqrt(ev))@Q.T, (Q/np.sqrt(ev))@Q.T

def factor(name,C,G):
    cr,ci=sqrt_psd(C)
    gr,_=sqrt_psd(G)
    _,ss,vt=svd(gr@A@cr,full_matrices=False)
    Q=vt[:32].T
    U=A@cr@Q
    V=Q.T@ci
    # Balance the factor norms; does not change their product.
    scale=np.sqrt(np.maximum(np.linalg.norm(V,axis=1),1e-30)/
                  np.maximum(np.linalg.norm(U,axis=0),1e-30))
    U*=scale
    V/=scale[:,None]
    np.savez('/work/'+name+'.npz',U=U.astype(np.float64),V=V.astype(np.float64))
    print(name,"weighted residual fraction",np.sum(ss[32:]**2)/np.sum(ss**2),
          "matrix norm",np.linalg.norm(U@V),
          "factor max",max(abs(U).max(),abs(V).max()))
    return {'name':name,'path':'/work/'+name+'.npz'}

manifest=[]
manifest.append(factor('plain_svd',np.eye(64),np.eye(128)))
for cname in ['decoder','blend','pixel']:
    cv=covs[cname]; mean=means[cname]
    C=cv+np.outer(mean,mean)
    # A gate-correlation metric from weight projections of summary moments.
    # This is a Gram-matrix construction, not evaluation at any image.
    Gpre=A@cv@A.T
    spre=np.sqrt(np.maximum(np.diag(Gpre),1e-15))
    rg=np.clip(Gpre/np.outer(spre,spre),-1,1)
    tg=(A@mean+b)/spre
    Pg=bivprob(tg,rg)
    metrics={
        'input':np.eye(128),
        'heads':H+hd,
        'gates':H*Pg+.05*hd,
    }
    print(cname,"gate-probability metric quantiles",np.quantile(ndtr(tg),[0,.1,.5,.9,1]))
    for gname,G in metrics.items():
        manifest.append(factor(cname+'_'+gname,C,G))
np.savez('/work/design_metrics.npz', Cw=Cw, Cc=Cc, mw=mw, mc=mc, H=H,
         decoder_cov=covs['decoder'], blend_cov=covs['blend'], pixel_cov=covs['pixel'])
with open('/work/candidates.json','w') as f: json.dump(manifest,f,indent=2)
print("Prebuilt candidates:",[m['name'] for m in manifest])
