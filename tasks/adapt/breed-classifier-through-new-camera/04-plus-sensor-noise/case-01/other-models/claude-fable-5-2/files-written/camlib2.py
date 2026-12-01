
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L
from scipy.stats import norm
from scipy.optimize import brentq

def var_(A, R): return np.einsum('ki,ij,kj->k', A, R, A)
def relu_mean(mu, sd): return mu*norm.cdf(mu/sd) + sd*norm.pdf(mu/sd)

def make(R, policy='mmse', c=0.0, ac_only_core=False):
    """R = camlib.build(prior). policies: mmse | vm (scalar variance match) | vmac (DC/AC split, each variance-matched)"""
    K = R['K']; Gm = R['Gm']; Rpp, Ryy = R['Rpp'], R['Ryy']
    Dn = np.kron(np.diag(R['D']), np.eye(15))
    b = L.SRC['conv1_b']
    mp_rep = np.repeat(R['mp'], 15); my_rep = np.repeat(R['my'], 15)
    Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45)
    Kac = K - Kdc
    Pdc = Kdc @ Gm; Pac = Kac @ Gm
    muz = K @ mp_rep + b
    varz = var_(K, Rpp)
    info = {}
    if policy == 'mmse':
        Kpp = K @ Gm; a_ac = np.ones(32); a_dc = np.ones(32)
    elif policy == 'vm':
        a = np.sqrt(varz/var_(K @ Gm, Ryy)); Kpp = a[:, None]*(K @ Gm); a_ac = a; a_dc = a
    elif policy == 'vmac':
        vd = var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(var_(Pdc, Ryy), 1e-12)), 1.0)
        a_ac = np.sqrt(var_(Kac, Rpp)/var_(Pac, Ryy))
        Kpp = a_dc[:, None]*Pdc + a_ac[:, None]*Pac
    theta = np.zeros(32); f = np.ones(32)
    if c > 0:
        msrc = relu_mean(muz, np.sqrt(varz))
        for k in range(32):
            def filt(fk): return a_dc[k]*Pdc[k] + fk*a_ac[k]*Pac[k]
            def gap(fk):
                w = filt(fk); sd = np.sqrt(w @ Ryy @ w); th = c*np.sqrt(w @ Dn @ w)
                return relu_mean(muz[k]-th, sd) - msrc[k]
            fk = brentq(gap, 1.0, 20.0) if gap(1.0) < 0 else 1.0
            w = filt(fk); Kpp[k] = w; theta[k] = c*np.sqrt(w @ Dn @ w); f[k] = fk
    bp = muz - Kpp @ my_rep - theta
    info.update(a_ac=a_ac, a_dc=a_dc, theta=theta, f=f, noise_sd=np.sqrt(var_(Kpp, Dn)), sd=np.sqrt(var_(Kpp, Ryy)), sdz=np.sqrt(varz), muz=muz)
    return Kpp, bp, info
