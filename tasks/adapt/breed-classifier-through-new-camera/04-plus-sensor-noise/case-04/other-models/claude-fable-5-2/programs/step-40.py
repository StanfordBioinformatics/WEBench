# WHY: Refine the analytic second-layer correction: fit it through the origin (no constant, so zero-padded conv2 taps get no spurious correction), and check, within the same prior model, that corrected activations keep the source's per-unit mean and variance. Weights + camera equations + prior only; no network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior(); cand = np.load('/work/cand2_vm.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
M = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b'], scales=scales)
wts, eta, chi = M['wts'], M['eta'], M['chi']; delta = chi-eta
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
def relu_m2(m, v):
    s = np.sqrt(np.maximum(v,1e-12)); return (m*m+s*s)*ndtr(m/s) + m*s*phi(m/s)
E2h = wts@relu_m2(M['ms'], M['vs'])                 # source: E[h^2] per unit
Eh = wts@chi; Ehn = wts@eta
Wc = np.einsum('n,nij->ij', wts, M['covh'])
S2 = Wc + (wts[:,None]*eta).T@eta                  # E[h' h'^T]
Cdh = (wts[:,None]*delta).T@eta                    # E[delta h'^T]
K0 = Cdh@np.linalg.inv(S2 + 1e-4*np.trace(S2)/32*np.eye(32))
Kc, cc, ic = camlib.k_correction(M)
def stats(K, const):
    A = np.eye(32)+K
    mean_new = A@Ehn + const
    m2_new = np.diag(A@S2@A.T) + 2*const*(A@Ehn) + const**2
    sys_res = wts@((delta - eta@K.T - const)**2)
    added = np.einsum('oi,ij,oj->o', K, Wc, K)
    return mean_new, m2_new, sys_res, added
for nm,(K,c) in {'none':(np.zeros((32,32)), np.zeros(32)), 'centred K + const':(Kc,cc), 'through-origin K0':(K0,np.zeros(32))}.items():
    mn, m2, sr, ad = stats(K, c)
    print("%-20s systematic residual %.3f + added fluct %.3f = %.3f | mean act: rms rel err %.3f | E[h^2] ratio new/source: mean %.3f min %.3f max %.3f | var ratio mean %.3f" % (nm, sr.sum(), ad.sum(), sr.sum()+ad.sum(), np.sqrt((((mn-Eh)/Eh)**2).mean()), (m2/E2h).mean(), (m2/E2h).min(), (m2/E2h).max(), ((m2-mn**2)/(E2h-Eh**2)).mean()))
mn, m2, sr, ad = stats(K0, np.zeros(32))
print("through-origin: per-unit E[h^2] ratio:", m2/E2h)
print("through-origin: per-unit mean ratio:", mn/Eh)
print("|K0| fro %.3f max %.3f ; |K0-Kc| fro %.3f" % (np.linalg.norm(K0), np.abs(K0).max(), np.linalg.norm(K0-Kc)))
camlib.apply_k(W, cand, K0, np.zeros(32), '/work/cand5_vmK0.npz')
np.savez('/work/K0_gsm.npz', K=K0)
d = np.load('/work/cand5_vmK0.npz'); print("saved cand5_vmK0: conv2_b unchanged:", np.allclose(d['conv2_b'], np.asarray(W['conv2_b'])), " conv2_w rel change %.3f" % (np.linalg.norm(d['conv2_w']-np.asarray(W['conv2_w']))/np.linalg.norm(np.asarray(W['conv2_w']))))
