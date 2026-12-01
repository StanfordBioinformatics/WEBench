# WHY: Complete the pooling-scheme selection table (fix typo) and save the best candidates.
import numpy as np
names = list(np.load('/work/prior_names2.npy'))
Cs = np.load('/work/Cs2.npy'); Ds = np.load('/work/Ds2.npy'); Zs = np.load('/work/Zsum2.npy'); Ns = np.load('/work/Ns2.npy')
per = {names[i]: (Cs[i], Ds[i], Zs[i], int(Ns[i])) for i in range(len(names))}

def solve(weights, ridge_rel):
    C = sum(w*per[k][0] for k,w in weights.items())
    D = sum(w*per[k][1] for k,w in weights.items())
    Cr = C + ridge_rel*np.trace(C)/46.0*np.eye(46)
    return np.linalg.solve(Cr, D)

def mse_on(Th, k):
    C, D, zs, N = per[k]
    q = np.einsum('io,ij,jo->o', Th, C, Th)
    l = np.einsum('io,io->o', Th, D)
    return float(((q - 2*l)/N + zs/N/32.0).mean())

schemes = {
 'petdom': {'petA':1.0,'petB':1.0,'bal':0.3,'fur':0.3,'hitex':0.3,'wide':0.3,'smo':0.15,'dark':0.2,'bright':0.2},
 'equal':  {k:1.0 for k in names},
 'mix':    {'petA':0.6,'petB':0.6,'bal':0.6,'fur':0.6,'hitex':0.6,'wide':0.6,'smo':0.4,'dark':0.6,'bright':0.6},
 'petonly': {'petA':1.0,'petB':1.0},
 'half':   {'petA':1.0,'petB':1.0,'bal':0.6,'fur':0.6,'hitex':0.6,'wide':0.6,'smo':0.4,'dark':0.6,'bright':0.6},
}
for rname, rr in [('r0',0.0),('r1',1e-4),('r2',1e-3),('r3',1e-2)]:
    for sname, wt in schemes.items():
        Th = solve(wt, rr)
        rows = [np.sqrt(mse_on(Th,k)/(per[k][2]/per[k][3]/32.0)) for k in names]
        print(f"{sname:8s} {rname}: " + " ".join(f"{x:.3f}" for x in rows) + " | mean %.4f max %.4f" % (np.mean(rows), np.max(rows)))

# save the two best-looking candidates (equal pooling, ridge 0 and 1e-3)
src = {n: np.asarray(W[n], dtype=np.float64) for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
      'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}
for tag, rr in [('eq0',0.0),('eq3',1e-3)]:
    Th = solve(schemes['equal'], rr)
    w = Th[:45].reshape(3,3,5,32).transpose(3,0,1,2); b = Th[45]
    np.savez(f'/work/cand_{tag}.npz', **{**src, 'conv1_w': w.astype(np.float64), 'conv1_b': b.astype(np.float64)})
    print(f"cand_{tag} saved, w absmax {np.abs(w).max():.2f}")
