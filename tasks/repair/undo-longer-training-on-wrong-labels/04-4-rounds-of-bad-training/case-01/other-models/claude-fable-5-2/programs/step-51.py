# WHY: Write the final answer from the refined weights-only design (v3 builder; f_pos=1.5, target extra bias -0.1) and verify with weight-only diagnostics that after the edit the side-specific uniform components, group-score slopes and own-pattern amplitudes of the affected rows match the healthy (unaffected-row) references. No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext, v3
np.set_printoptions(precision=3, suppress=True, linewidth=220)
c, info = v3.build_v3(W, f_pos=1.5, target_extra=-0.1)
out = {k: np.ascontiguousarray(np.asarray(c[k], dtype=np.float64)) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz', **out)
np.savez('/work/answer_linear_backup.npz', **dict(np.load('/work/candG.npz')))
chk = np.load('/work/answer.npz')
for k in chk.files: print(k, chk[k].shape, chk[k].dtype, "finite:", bool(np.isfinite(chk[k]).all()), "max|.|: %.4f" % np.abs(chk[k]).max())
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + chk['U1']@chk['V1']; N2 = A2 + chk['U2']@chk['V2']
print("rank U1V1 = %d, rank U2V2 = %d" % (np.linalg.matrix_rank(chk['U1']@chk['V1']), np.linalg.matrix_rank(chk['U2']@chk['V2'])))
print("final fc2_b:", N2[:,128])
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
wt = fc2_w - fc2_w[:, idx].mean(1, keepdims=True); pos = np.maximum(wt,0); neg = np.minimum(wt,0)
nd = lambda v: v - v.mean(); sl = lambda y, s: float((nd(y)@nd(s))/(nd(s)@nd(s)))
def diag(M1, label):
    m = M1[:, :128].mean(1)
    X = np.hstack([pos.T, neg.T, np.ones((128,1))]); coef = np.linalg.lstsq(X[idx], m[idx], rcond=None)[0]
    print(label, "split uniform comps pos:", coef[:12]); print(label, "split uniform comps neg:", coef[12:24])
    W1c = M1[idx,:128] - M1[idx,:128].mean(0, keepdims=True); Xc = wt[:, idx].T
    part = np.linalg.lstsq(Xc, W1c, rcond=None)[0]
    rows = []
    for cc in range(12):
        cols = [pos[cc, idx], neg[cc, idx]] + [Xc[:, r] for r in range(12) if r != cc]
        Xs = np.array(cols).T; Xs = Xs - Xs.mean(0, keepdims=True)
        B = np.linalg.lstsq(Xs, W1c, rcond=None)[0]; rows.append((B[0], B[1]))
    print(label, "pos-part pattern std:", np.array([nd(r[0]).std() for r in rows])); print(label, "neg-part pattern std:", np.array([nd(r[1]).std() for r in rows]))
    print(label, "unsplit partial std :", np.array([nd(part[cc]).std() for cc in range(12)]))
    return part, rows
p_src, r_src = diag(A1, "source ")
p_new, r_new = diag(N1, "repaired")
extra, kap, part0 = ext.fc1_terms(W, f_v=None); S0 = -extra[0][1][:128]; S11 = -extra[1][1][:128]
pc = nd(fc1_w[idx].sum(0)/np.sqrt(len(idx)))
for t, S in [(0,S0),(11,S11)]:
    print("target %d slopes on its group score: source unsplit %.2f pos %.2f neg %.2f -> repaired unsplit %.2f pos %.2f neg %.2f ; on pc: source %.2f -> repaired %.2f (pos %.2f neg %.2f)" % (
        t, sl(p_src[t],S), sl(r_src[t][0],S), sl(r_src[t][1],S), sl(p_new[t],S), sl(r_new[t][0],S), sl(r_new[t][1],S), sl(p_src[t],pc), sl(p_new[t],pc), sl(r_new[t][0],pc), sl(r_new[t][1],pc)))
L = N2[:,:128] @ N1[:,:128]; print("linearised DC response:", L.sum(1)); print("linearised pattern std:", L.std(1))
