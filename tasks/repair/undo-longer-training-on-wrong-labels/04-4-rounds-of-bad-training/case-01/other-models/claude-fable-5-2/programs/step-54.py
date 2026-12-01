# WHY: Final rebuild (weights-only): identical to the refined design, but the own-pattern re-amplification of each vanished row uses its own variance-matching factor (healthy positive-side pattern std 0.288 divided by the row's), instead of a common factor. Writes /work/answer.npz and prints diagnostics. No network is run here.
import sys, importlib; sys.path.insert(0,'/work')
import numpy as np, lib, ext, v3
src = open('/work/v3.py').read()
src = src.replace("u = (f_pos - 1.0)*pos[j]; v = np.zeros(129); v[:128] = nd(Pp); terms.append((u, v))",
                  "fj = (stds_u/float(nd(Pp).std())) if f_pos is None else f_pos\n        info.setdefault('f_rows', {})[j] = float(fj)\n        u = (fj - 1.0)*pos[j]; v = np.zeros(129); v[:128] = nd(Pp); terms.append((u, v))")
open('/work/v3b.py','w').write(src)
import v3b
np.set_printoptions(precision=3, suppress=True, linewidth=220)
c, info = v3b.build_v3(W, f_pos=None, target_extra=-0.1)
print("per-row own-pattern factors:", {k: round(v,3) for k, v in info['f_rows'].items()})
print("uniform-term damage coefficients pos:", info['dam_p'], " neg:", info['dam_n'], " rho %.3f" % info['rho'])
print("kappa row0 (pos,neg):", np.round(info['kappa_0'],3), " row11:", np.round(info['kappa_11'],3), " kb (unsplit,pos,neg):", np.round(info['kb'][:3],3))
out = {k: np.ascontiguousarray(np.asarray(c[k], dtype=np.float64)) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz', **out)
chk = np.load('/work/answer.npz')
for k in chk.files: print(k, chk[k].shape, chk[k].dtype, "finite:", bool(np.isfinite(chk[k]).all()), "max|.|: %.4f" % np.abs(chk[k]).max())
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + chk['U1']@chk['V1']; N2 = A2 + chk['U2']@chk['V2']
print("rank U1V1 = %d, rank U2V2 = %d" % (np.linalg.matrix_rank(chk['U1']@chk['V1']), np.linalg.matrix_rank(chk['U2']@chk['V2'])))
print("final fc2_b:", N2[:,128]); print("fc2 columns 53,14 zero:", bool(np.allclose(N2[:, [53,14]], 0)))
L = N2[:,:128] @ N1[:,:128]; print("linearised DC response:", L.sum(1)); print("linearised pattern std:", L.std(1))
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True); pos = np.maximum(wt,0); neg = np.minimum(wt,0); Xc = wt[:, idx].T
nd = lambda v: v - v.mean()
W1c = N1[idx,:128] - N1[idx,:128].mean(0, keepdims=True)
stds = []
for cc in range(12):
    cols = [pos[cc, idx], neg[cc, idx]] + [Xc[:, r] for r in range(12) if r != cc]
    Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
    B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]; stds.append(nd(B[0]).std())
print("repaired pos-part pattern std per row:", np.array(stds))
prev = np.load('/work/candV3.npz'); print("fc1 edit diff vs candV3 (Frobenius): %.3f" % np.linalg.norm(chk['U1']@chk['V1'] - prev['U1']@prev['V1']))
