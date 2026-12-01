# WHY: Derive weight-only Gaussian moments to supply a compression metric; no network is run at any input.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

def phi(t):
    return np.exp(-0.5*t*t)/np.sqrt(2*np.pi)

def joint_positive(t, corr, order=96):
    # Analytic bivariate Gaussian probability, evaluated by deterministic quadrature.
    t = np.asarray(t)
    r = np.clip(corr, -1.0, 1.0)
    angle = np.arcsin(r)
    nodes, weights = leggauss(order)
    out = np.outer(ndtr(t), ndtr(t))
    aa, bb = t[:,None], t[None,:]
    for node, weight in zip(nodes, weights):
        theta = angle*(node+1)/2
        sine = np.sin(theta)
        den = np.maximum(np.cos(theta)**2, 1e-28)
        exponent = -(aa*aa-2*sine*aa*bb+bb*bb)/(2*den)
        out += weight*angle/(4*np.pi)*np.exp(np.minimum(exponent,0))
    np.fill_diagonal(out, ndtr(t))
    return (out+out.T)/2

def gaussian_relu_moments(linear_mean, linear_cov):
    # Distributional moments, not hidden activations for any input.
    sd = np.sqrt(np.maximum(np.diag(linear_cov),1e-24))
    t = linear_mean/sd
    corr = np.clip(linear_cov/np.outer(sd,sd), -1,1)
    p = ndtr(t)
    q = joint_positive(t,corr)
    aa,bb = t[:,None],t[None,:]
    den = np.maximum(1-corr*corr,1e-20)
    root = np.sqrt(den)
    second = ((corr+aa*bb)*q
        + aa*phi(bb)*ndtr((aa-corr*bb)/root)
        + bb*phi(aa)*ndtr((bb-corr*aa)/root)
        + root/(2*np.pi)*np.exp(np.minimum(-(aa*aa-2*corr*aa*bb+bb*bb)/(2*den),0)))
    second *= np.outer(sd,sd)
    first = sd*(phi(t)+t*p)
    np.fill_diagonal(second,sd*sd*((1+t*t)*p+t*phi(t)))
    covariance = second-np.outer(first,first)
    return first,(covariance+covariance.T)/2

def psd_root(a, inverse=False, floor=1e-10):
    v,q = np.linalg.eigh((a+a.T)/2)
    v = np.maximum(v, max(v.max(),1e-30)*floor)
    return (q*(1/np.sqrt(v) if inverse else np.sqrt(v)))@q.T

def factor_weighted(w, H, C, rank=32):
    hs,hi = psd_root(H),psd_root(H,inverse=True)
    cs,ci = psd_root(C),psd_root(C,inverse=True)
    u,s,v = np.linalg.svd(hs@w@cs, full_matrices=False)
    U = hi@(u[:,:rank]*np.sqrt(s[:rank]))
    V = (np.sqrt(s[:rank])[:,None]*v[:rank])@ci
    return U,V,s
'''
open("/work/geometry.py","w").write(code)
exec(code)

z=np.load("/work/source_arrays.npz")
hm,hc=gaussian_relu_moments(z["e1"],z["D1"]@z["D1"].T)
dm=z["D2"]@hm+z["e2"]
dc=z["D2"]@hc@z["D2"].T
print("Decoder-derived mean:\n",dm.reshape(8,8))
print("Decoder-derived variance:\n",np.diag(dc).reshape(8,8))
print("Decoder covariance trace:",np.trace(dc))
print("Decoder covariance eigenvalues:",np.linalg.eigvalsh(dc)[::-1])
print("Decoder moment minimum covariance eigenvalues:",np.linalg.eigvalsh(hc)[0],np.linalg.eigvalsh(dc)[0])
np.savez("/work/decoder_geometry.npz",mean=dm,cov=dc)
