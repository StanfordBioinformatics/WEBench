# WHY: Rebuild the measurement candidate (fix boolean-index bug). It only writes an npz in the submission schema; it will be run via EXECUTE.
import numpy as np
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
cn = np.linalg.norm(fc2_w, axis=0); sac = [int(v) for v in np.argsort(cn)[:4]]
m = fc1_w.mean(1)
X12 = np.hstack([fc2_w.T, np.ones((128,1))]); coef = np.linalg.lstsq(X12, m, rcond=None)[0]; fit = X12@coef
hi = fc1_w[np.argsort(fit)[96:]].mean(0); lo = fc1_w[np.argsort(fit)[:32]].mean(0); diff = hi - lo
ch_hi = np.argsort(-diff)[:32]; ch_lo = np.argsort(diff)[:32]; ch_attneg = np.where(W['attn_q'] < 0)[0]
newrows = np.zeros((4,129))
newrows[0,:128] = 1.0; newrows[1,ch_attneg] = 1.0; newrows[2,ch_hi] = 1.0; newrows[3,ch_lo] = 1.0
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
for a, r in enumerate(sac):
    U1[r,a] = 1.0; V1[a] = newrows[a] - A1[r]
keep = np.ones(128, bool); keep[sac] = False
up = np.where(keep & (fit > np.median(fit)))[0]; dn = np.where(keep & (fit <= np.median(fit)))[0]; keepi = np.where(keep)[0]
N2 = np.zeros((12,129))
N2[0, sac[0]] = 1.0; N2[1, keepi] = 1.0
N2[2, 53] = 1.0; N2[3, 14] = 1.0; N2[4, 10] = 1.0; N2[5, 41] = 1.0
N2[6, sac[1]] = 1.0; N2[7, sac[2]] = 1.0
N2[8, up] = 1.0; N2[9, dn] = 1.0
N2[10, sac[3]] = 1.0; N2[11, 128] = 1.0
U2 = np.eye(12); V2 = N2 - A2
np.savez('/work/meas1.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("meas1 saved; sacrificed:", sac, "#attn-neg channels:", len(ch_attneg), "n up/dn:", len(up), len(dn))
print("check new fc1 rows equal targets:", np.allclose((A1 + U1@V1)[sac], newrows), " new fc2 equals N2:", np.allclose(A2 + U2@V2, N2))
np.save('/work/fit.npy', fit); np.save('/work/chdiff.npy', diff)
