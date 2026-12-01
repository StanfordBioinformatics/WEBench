# WHY: Regenerate probes with strictly valid signs (x0,x1 in {-1,+1}) and save (typo fix).
import numpy as np
T = 256
g = 63/128.0
def build(fn, T=T):
    return np.array([[fn(t)[0], fn(t)[1], fn(t)[2]] for t in range(1, T+1)], float)
pats = []
pats.append(("c11",    lambda t: (1.0, 1.0, 0.0)))
pats.append(("c1m",    lambda t: (1.0, -1.0, 0.0)))
pats.append(("cm1",    lambda t: (-1.0, 1.0, 0.0)))
pats.append(("cmm",    lambda t: (-1.0, -1.0, 0.0)))
pats.append(("alts",   lambda t: (1.0 - 2*((t-1) % 2), 1.0, 0.0)))
pats.append(("altt",   lambda t: (1.0, 1.0 - 2*((t-1) % 2), 0.0)))
pats.append(("ip",     lambda t: (1.0 - 2*((t-1) % 2), 1.0 - 2*((t-1) % 2), 0.0)))
pats.append(("ap",     lambda t: (1.0 - 2*((t-1) % 2), -(1.0 - 2*((t-1) % 2)), 0.0)))
rngA = np.random.default_rng(101); sA = rngA.choice([-1.0,1.0],T); tA = rngA.choice([-1.0,1.0],T)
pats.append(("rndA",   lambda t: (sA[t-1], tA[t-1], 0.0)))
rngB = np.random.default_rng(202); sB = rngB.choice([-1.0,1.0],T); tB = rngB.choice([-1.0,1.0],T)
pats.append(("rndB",   lambda t: (sB[t-1], tB[t-1], 0.0)))
pats.append(("spkP5",  lambda t: (1.0, 1.0, g if t==5 else 0.0)))
pats.append(("spkM5",  lambda t: (1.0, 1.0, -g if t==5 else 0.0)))
pats.append(("altA",   lambda t: (1.0, 1.0, g*(1-2*((t-1)%2)))))
rngC = np.random.default_rng(303); aC = (2*rngC.integers(0,128,T)-127)/128.0
pats.append(("rnx2",   lambda t: (1.0, 1.0, aC[t-1])))
pats.append(("reg2t",  lambda t: (1.0, 1.0, 127/128.0 if t in (1,2) else 0.0)))
pats.append(("negrun", lambda t: (1.0, 1.0, -127/128.0)))
X = np.stack([build(f) for _, f in pats])
assert np.all(np.isin(X[:,:,0],[-1,1])) and np.all(np.isin(X[:,:,1],[-1,1]))
assert np.all(np.abs(X[:,:,2])<=1)
np.save('/work/p2.npy', X)
print("saved", X.shape, "ok; ip head:", X[6,:4].tolist(), "names:", [p[0] for p in pats])
