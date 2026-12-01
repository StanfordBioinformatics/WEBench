# WHY: Build candidate D2 ("direct reconstruction"): same one-sided fc1 restoration as Y2, but the eight affected logits are read out directly with the drift-corrected fc2 rows (suppressed rows raised, boosted rows lowered), unaffected rows unchanged. Running it via EXECUTE lets me compare the level of the reconstructed logits with the merged-class base used in Y2. Also save the 16 second-set probes in one file.
import numpy as np
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]
rs = F.sum(1); ex = np.maximum(rs-rs.mean(),0)
D=0.0283; E=0.0154; sig_s=0.016; sig_b=0.004; Dbias=0.033; Ebias=0.018
R = G.copy(); r = b2.copy()
for a in sup: R[a] = G[a] + D + sig_s*ex; r[a] = b2[a] + Dbias
for b in boost: R[b] = G[b] - E - sig_b*ex; r[b] = b2[b] - Ebias
V2 = np.hstack([R, r[:,None]]) - np.hstack([G, b2[:,None]])
y2 = np.load('/work/Y2.npz')
np.savez('/work/D2.npz', U1=y2['U1'], V1=y2['V1'], U2=np.eye(12), V2=V2)
X = np.vstack([np.load('/work/probes2a.npy'), np.load('/work/probes2b.npy')])
np.save('/work/probes2.npy', X)
print('saved D2 and probes2', X.shape)
