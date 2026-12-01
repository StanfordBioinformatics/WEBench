# WHY: Build the final candidate F: as D1 (suppressed rows: common uniform-direction shift + shared fault-pattern removal + common u7 loading shift; target rows: support-graded un-boost + restoration of the measured deficit on never-source-active units; bias shifts; no fc1 change), with the un-boost amplitude set to 0.05 per unit, the Adam flip-phase displacement read directly from the lowest-ranked units of the British Shorthair row. Print weights-only summaries and save.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']
sf = np.load('/work/support_fracs.npz'); aA = sf['aA']; aB = sf['aB']
cp = np.load('/work/c6_parts.npz'); u7 = cp['u7']; shift7 = float(cp['shift7'])
pooled = fc2_w[una].ravel()
qsh = [np.quantile(fc2_w[3], q) - np.quantile(pooled, q) for q in (0.02, 0.10, 0.25)]
print("BSH row: shift of the 2%, 10%, 25% quantiles vs pooled unaffected rows:", np.round(qsh, 4), "mean %.4f" % np.mean(qsh))
d_core = 0.05
ms_A = W2n[[2,8,10]].mean(0); ms_B = W2n[[5,9,11]].mean(0)
defA = fc2_w[3, aA == 0].mean() - ms_A[aA == 0].mean(); defB = fc2_w[6, aB == 0].mean() - ms_B[aB == 0].mean()
ramp = lambda a: np.minimum(1.0, a/(2/3))
WF = W2n.copy()
WF[sup] += shift7*u7
WF[3] = fc2_w[3] - d_core*ramp(aA) - defA*(aA == 0)
WF[6] = fc2_w[6] - d_core*ramp(aB) - defB*(aB == 0)
bF = fc2_b.copy(); bF[sup] += fc2_b[una].mean() - fc2_b[sup].mean(); bF[[3,6]] -= d_core
print("deficits on never-source-active units: BSH %.4f (n=%d), Hav %.4f (n=%d)" % (defA, (aA == 0).sum(), defB, (aB == 0).sum()))
print("row means: given", np.round(fc2_w.mean(1), 4), "\n           new  ", np.round(WF.mean(1), 4))
print("row norms: given", np.round(np.linalg.norm(fc2_w, axis=1), 3), "\n           new  ", np.round(np.linalg.norm(WF, axis=1), 3))
print("biases: given", np.round(fc2_b, 3), "\n        new  ", np.round(bF, 3))
U2 = np.eye(12); V2 = np.hstack([WF - fc2_w, (bF - fc2_b)[:, None]])
U1 = np.zeros((128, 12)); V1 = np.zeros((12, 129))
np.savez('/work/F.npz', U1=U1, V1=V1, U2=U2, V2=V2)
np.savez('/work/F_parts.npz', WF=WF, bF=bF)
print("max |V2| %.3f ; finite:" % np.abs(V2).max(), np.isfinite(V2).all(), "; unaffected rows unchanged:", np.allclose(WF[una], fc2_w[una]))
