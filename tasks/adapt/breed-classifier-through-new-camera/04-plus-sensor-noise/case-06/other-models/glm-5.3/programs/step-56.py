# WHY: Complete the LOO cross-prior evaluation with correct quadratic-form shapes.
import numpy as np
names = list(np.load('/work/prior_names.npy'))
Cs = np.load('/work/Cs.npy'); Ds = np.load('/work/Ds.npy'); Zn = np.load('/work/Znorms.npy')
per = {names[i]: (Cs[i], Ds[i], Zn[i]) for i in range(len(names))}

def mse_on(Th, k):
    C, D, zn = per[k]
    return float(Th @ (C @ Th) - 2*Th @ D + zn)

def solve(weights, ridge_rel):
    C = sum(w*per[k][0] for k,w in weights.items())
    D = sum(w*per[k][1] for k,w in weights.items())
    C = C + ridge_rel*np.trace(C)/46*np.eye(46)
    return np.linalg.solve(C, D)

schemes = {
 'petdom': {'petA':1.0,'petB':1.0,'bal':0.3,'fur':0.3,'hitex':0.3,'wide':0.3,'smo':0.15,'dark':0.2,'bright':0.2},
 'equal':  {k:1.0 for k in names},
 'mix':    {'petA':0.6,'petB':0.6,'bal':0.6,'fur':0.6,'hitex':0.6,'wide':0.6,'smo':0.4,'dark':0.6,'bright':0.6},
 'petonly': {'petA':1.0,'petB':1.0},
}
print("priors:", list(names))
for rname, rr in [('r0',0.0),('r1',1e-4),('r2',1e-3),('r3',1e-2)]:
    for sname, wt in schemes.items():
        Th = solve(wt, rr)
        rows = [np.sqrt(mse_on(Th,k)/per[k][2]) for k in names]
        print(f"{sname:8s} {rname}: " + " ".join(f"{x:.3f}" for x in rows) + " | mean %.4f max %.4f" % (np.mean(rows), np.max(rows)))
