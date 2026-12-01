# WHY: Final constrained model comparison. Under AdamW with 32 steps, any consistently-signed
# gradient moves a parameter by at most ~0.032; absorbed and keeper shifts within a merged group
# are comparable in magnitude (keeper ~ kappa * absorbed), and the rowmean shift is phi times the
# bias shift (0.45<=phi<=0.95, since only 'live' h-components move). Upweighted healthy breeds get
# a comparable bias lift but their trio shows NO shift. I profile the likelihood of all 24
# (rm, bias) observations under each hypothesis with these hard mechanistic constraints, then
# apply the prior over the 124 relabelings (all-merged: 64/124; two-merged: 16/124; etc.)
# times the probability the upweight lands on the observed high breed (<=1/4).
import numpy as np
from scipy.optimize import minimize

def get(name):
    try: return W[name]
    except Exception: return getattr(W, name)

fc2w = np.array(get('fc2_w'), float); fc2b = np.array(get('fc2_b'), float)
rm = fc2w.mean(1); bb = fc2b.copy()
GA, GB, GC = [0,1,3,10], [2,4,7,9], [5,6,8,11]
names = ["AmBulldog","PitBull","Bombay","Boxer","BritSH","GreatPyr","Havanese",
         "RusBlue","Samoyed","Sphynx","StaffBT","Wheaten"]

# hypotheses: (merged_groups_with_keeper, upweighted_classes)
hyps = {
 'H1 all3 merged->10,7,11': ({GA:10, GB:7, GC:11}, []),
 'H2 B,C merged; 10 upw'  : ({GB:7, GC:11}, [10]),
 'H3 A,C merged; 7 upw'  : ({GA:10, GC:11}, [7]),
 'H4 A,B merged; 11 upw' : ({GA:10, GB:7}, [11]),
 'H5 only C merged; 10,7 upw': ({GC:11}, [10,7]),
 'H6 only B merged; 10,11 upw': ({GB:7}, [10,11]),
 'H7 only A merged; 7,11 upw': ({GA:10}, [7,11]),
 'H8 B,C merged, no upw' : ({GB:7, GC:11}, []),
}

def unpack(theta, merged, ups):
    # theta: [kappa, phi, mur, sb_r, mub, sb_b] + t_g per merged group + (u,psi) per upweight
    kappa, phi = theta[0], theta[1]
    mur, sr, mub, sb = theta[2], theta[3], theta[4], theta[5]
    p = 6
    tg = theta[p:p+len(merged)]; p += len(merged)
    ups_params = theta[p:p+2*len(ups)]
    return kappa, phi, mur, sr, mub, sb, tg, ups_params

def negll(theta, merged, ups, verbose=False):
    kappa, phi, mur, sr, mub, sb, tg, up = unpack(theta, merged, ups)
    if not (0.6<=kappa<=1.45 and 0.45<=phi<=0.95): return 1e6
    if not (0.004<=sr<=0.014 and 0.035<=sb<=0.11): return 1e6
    if np.any(tg<0.006) or np.any(tg>0.033): return 1e6
    d_rm = np.zeros(12); d_b = np.zeros(12)
    for gi,(g,k) in enumerate(merged.items()):
        if kappa*tg[gi] > 0.033: return 1e6
        for c in g:
            if c==k: d_b[c]= kappa*tg[gi]; d_rm[c]= phi*kappa*tg[gi]
            else:    d_b[c]= -tg[gi];     d_rm[c]= -phi*tg[gi]
    for i,c in enumerate(ups):
        u, psi = up[2*i], up[2*i+1]
        if not (0.0<=u<=0.033 and 0.30<=psi<=0.95): return 1e6
        d_b[c]= u; d_rm[c]= psi*u
    ll = -0.5*(((rm-d_rm-mur)/sr)**2 + np.log(2*np.pi*sr**2)).sum() \
         -0.5*(((bb-d_b-mub)/sb)**2 + np.log(2*np.pi*sb**2)).sum()
    return -ll

results = {}
rng = np.random.RandomState(7)
for hname,(merged, ups) in hyps.items():
    nmg, nu = len(merged), len(ups)
    dim = 6 + nmg + 2*nu
    best = 1e18; bestx = None
    for trial in range(6):
        if trial==0:
            x0 = np.array([1.0,0.75,-0.015,0.008,0.0,0.07] + [0.019]*nmg + [0.02,0.6]*nu)
        else:
            x0 = np.array([rng.uniform(0.6,1.45), rng.uniform(0.45,0.95),
                           rng.uniform(-0.035,0.0), rng.uniform(0.005,0.012),
                           rng.uniform(-0.03,0.05), rng.uniform(0.045,0.095)]
                          + [rng.uniform(0.008,0.03)]*nmg + [rng.uniform(0.005,0.03), rng.uniform(0.35,0.9)]*nu)
        r = minimize(negll, x0, args=(merged, ups), method='Nelder-Mead',
                     options=dict(maxiter=4000, maxfev=4000, xatol=1e-5, fatol=1e-5))
        if r.fun < best: best, bestx = r.fun, np.array(r.x)
    results[hname] = (best, bestx, merged, ups)

print("=== Constrained profile negative log-likelihood (lower = better fit) ===")
for hname,(v,x,merged,ups) in sorted(results.items(), key=lambda kv: kv[1][0]):
    npar = 6 + len(merged) + 2*len(ups)
    print("  %-28s  nll=%8.3f  npar=%d" % (hname, v, npar))
    kappa,phi,mur,sr,mub,sb,tg,up = unpack(x, merged, ups)
    print("      kappa=%.2f phi=%.2f mur=%.4f sr=%.4f mub=%.3f sb=%.3f t_g=%s up(u,psi)=%s"
          % (kappa,phi,mur,sr,mub,sb,np.round(tg,4),[(round(up[2*i],3),round(up[2*i+1],2)) for i in range(len(ups))]))

# prior-weighing: relabelings counts, times P(upweight lands on observed high breed) <= 1/4
prior = {'H1 all3 merged->10,7,11': 64, 'H2 B,C merged; 10 upw': 16, 'H3 A,C merged; 7 upw': 16,
         'H4 A,B merged; 11 upw': 16, 'H5 only C merged; 10,7 upw': 4, 'H6 only B merged; 10,11 upw': 4,
         'H7 only A merged; 7,11 upw': 4, 'H8 B,C merged, no upw': 16}
print("\n=== Posterior comparison (log-odds vs H1), with upweight-choice factor (1/4)^n_upw ===")
v1 = results['H1 all3 merged->10,7,11'][0]
for hname,(v,x,merged,ups) in sorted(results.items(), key=lambda kv: kv[1][0]):
    n_up = len(ups)
    logpost = -v + np.log(prior[hname]) - n_up*np.log(4)
    logpost1 = -v1 + np.log(64)
    print("  %-28s  logL=%.2f  logPost=%.2f   vs H1: %+.2f" % (hname, -v, logpost, logpost-logpost1))

# verify answer file
d = np.load("/work/answer.npz")
M = d['M']
print("\nAnswer file M:")
print(M.astype(int))
print("rows sum:", M.sum(1), " dtype:", M.dtype, " shape:", M.shape)
ok = all(M[c, {0:10,1:10,3:10,10:10,2:7,4:7,9:7,7:7,5:11,6:11,8:11,11:11}[c]]==1.0 for c in range(12))
print("M matches A->10, B->7, C->11:", ok)
