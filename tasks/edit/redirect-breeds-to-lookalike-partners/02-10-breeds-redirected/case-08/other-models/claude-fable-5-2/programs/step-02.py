# WHY: weights-only analysis: under a Gaussian model built from the fc2 Gram matrix, compare candidate merge designs (plain sum, tilt, gain/bias corrections) via Gaussian orthant probabilities
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.array(W['fc2_w']); red = np.array(W['redirect']).astype(int)
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
S = red[:,0]; T = red[:,1]
pair_of = np.zeros(20, int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
nrm = np.sqrt(np.diag(G))
vn = np.array([np.sqrt(G[s,s]+G[t,t]+2*G[s,t]) for s,t in red])
dn2 = np.array([G[s,s]+G[t,t]-2*G[s,t] for s,t in red])
print('pairs (s,t):', [(int(s),int(t)) for s,t in red])
print('||v_p|| (sum row norm):', vn)
print('||w_s-w_t||^2:', dn2)

def A_design(alpha=0.5, gains=None):
    A = np.zeros((10,20))
    for p,(s,t) in enumerate(red):
        A[p,t] = 2*alpha; A[p,s] = 2*(1-alpha)
    if gains is not None: A = A * gains[:,None]
    return A

def acc_merged(A, beta, kappa, zbar, eps=2e-4):
    # returns per-class probability that own pair wins, under z ~ N(zbar + kappa*G[:,c], G)
    out = np.zeros(20)
    for c in range(20):
        p = pair_of[c]
        mu = zbar + kappa*G[:,c]
        others = [q for q in range(10) if q!=p]
        Dm = np.array([A[p]-A[q] for q in others])
        m = Dm @ mu + np.array([beta[p]-beta[q] for q in others])
        C = Dm @ G @ Dm.T
        out[c] = mvn.cdf(m, mean=np.zeros(9), cov=C, abseps=eps, releps=eps, maxpts=200000)
    return out

def acc_orig(kappa, zbar, eps=1e-3):
    out = np.zeros(20)
    for c in range(20):
        mu = zbar + kappa*G[:,c]
        others = [j for j in range(20) if j!=c]
        Dm = np.zeros((19,20))
        for i,j in enumerate(others): Dm[i,c]=1; Dm[i,j]=-1
        m = Dm @ mu; C = Dm @ G @ Dm.T
        out[c] = mvn.cdf(m, mean=np.zeros(19), cov=C, abseps=eps, releps=eps, maxpts=400000)
    return out

c20, c10 = 1.867, 1.539
sbar = nrm.mean()
den = np.array([c20*(2*sbar - nrm[s]-nrm[t]) + c10*vn[p] for p,(s,t) in enumerate(red)])
g_b = den.mean()/den
g_n = (1/vn)/np.mean(1/vn)
print('gain (balance heuristic b):', g_b)
print('gain (plain normalization):', g_n)
t0=time.time()
for kappa in [1.5, 2.0, 2.5, 3.0]:
    for scen in ['zero','lda1','lda2']:
        if scen=='zero': zbar = np.zeros(20)
        elif scen=='lda1': zbar = -(kappa/2)*(np.diag(G)-np.diag(G).mean())
        else: zbar = -(2*kappa/2)*(np.diag(G)-np.diag(G).mean())
        ao = acc_orig(kappa, zbar)
        print(f'\n=== kappa/sigma={kappa} offsets={scen}: orig 20-class acc={ao.mean():.3f} (targets {ao[T].mean():.3f}, sources {ao[S].mean():.3f})  [t={time.time()-t0:.0f}s]')
        cands = {}
        cands['D0 sum'] = (A_design(0.5), np.zeros(10))
        cands['tilt .55'] = (A_design(0.55), np.zeros(10))
        cands['tilt .60'] = (A_design(0.60), np.zeros(10))
        cands['gain_b'] = (A_design(0.5, g_b), np.zeros(10))
        cands['gain_b^.5'] = (A_design(0.5, g_b**0.5), np.zeros(10))
        cands['gain_n'] = (A_design(0.5, g_n), np.zeros(10))
        cands['gain_n^.5'] = (A_design(0.5, g_n**0.5), np.zeros(10))
        # oracle LDA-merged (knows offsets and kappa): l_p = z_s+z_t - (zbar_s+zbar_t) - kappa/4*||v_p||^2
        beta_lda = np.array([-(zbar[s]+zbar[t]) - kappa/4*vn[p]**2 for p,(s,t) in enumerate(red)])
        cands['oracle LDA'] = (A_design(0.5), beta_lda)
        cands['D0+k/4|d|^2'] = (A_design(0.5), kappa/4*dn2)
        cands['gain_b tilt.55'] = (A_design(0.55, g_b), np.zeros(10))
        for name,(A,beta) in cands.items():
            a = acc_merged(A, beta, kappa, zbar)
            print(f'  {name:16s} all={a.mean():.3f} pres(targets)={a[T].mean():.3f} red(sources)={a[S].mean():.3f} | per-pair(t,s): ' + ' '.join(f'{a[t]:.2f}/{a[s]:.2f}' for s,t in red))
print('time', time.time()-t0)
