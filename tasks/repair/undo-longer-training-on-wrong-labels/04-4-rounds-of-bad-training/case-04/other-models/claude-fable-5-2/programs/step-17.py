# WHY: Build full candidate edits from weights-only formulas. fc2: suppressed rows get the common uniform (out-of-subspace ones-direction e) shift that equalises their mean e-loading with the unaffected rows, and the two shared non-uniform fault patterns removed; target rows get their excess loading on the two generic hidden directions (e, in-subspace ones p) removed. fc1: rank-1 correction q (x) ones so that the suppressed classes' linear template response to the uniform g-direction is shifted to the level of the other classes. Also a packed diagnostic network for target-row variants.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]; non = una + boo
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
P9 = U[:, :9]; Win = (fc2_w@P9)@P9.T; R = fc2_w - Win
e = one - P9@(P9.T@one); e /= np.linalg.norm(e)
p = P9@(P9.T@one); p /= np.linalg.norm(p)
_, s_, vt_ = np.linalg.svd(R[sup], full_matrices=False); phi = vt_[0]*np.sign(vt_[0].sum()); psi = vt_[1]
phi_o = phi - (phi@e)*e; phi_o /= np.linalg.norm(phi_o)
psi_o = psi - (psi@e)*e - (psi@phi_o)*phi_o; psi_o /= np.linalg.norm(psi_o)
Le = fc2_w@e; Lp = fc2_w@p; Lf = fc2_w@phi_o; Ls = fc2_w@psi_o
print("loadings e   :", Le, "\nloadings p   :", Lp, "\nloadings phi_o:", Lf, "\nloadings psi_o:", Ls)
ref = lambda L: L[una].mean()
W2n = fc2_w.copy()
shift_e = ref(Le) - Le[sup].mean()
for c in sup:
    W2n[c] = fc2_w[c] + shift_e*e - (Lf[c]-ref(Lf))*phi_o - (Ls[c]-ref(Ls))*psi_o
print("common e-shift for suppressed rows: %.3f (per unit %.4f)" % (shift_e, shift_e*e.mean()))
# target rows: remove excess on e and p relative to unaffected mean
tgt_rows = {}
for t in boo:
    tgt_rows[t] = fc2_w[t] - (Le[t]-ref(Le))*e - (Lp[t]-ref(Lp))*p
    print("target %s: e excess %.3f, p excess %.3f, row-mean change %.4f, |change| %.3f" % (names[t], Le[t]-ref(Le), Lp[t]-ref(Lp), (tgt_rows[t]-fc2_w[t]).mean(), np.linalg.norm(tgt_rows[t]-fc2_w[t])))
W2a = W2n.copy()
for t in boo: W2a[t] = tgt_rows[t]
b2n = fc2_b.copy()
bshift = fc2_b[una].mean() - fc2_b[sup].mean()
b2n[sup] += bshift
print("bias common shift for suppressed: %.3f" % bshift)
# fc1 generic correction
def fc1_fix(W2x, amp=1.0, positive_only=False):
    T = W2x@fc1_w; t = T@one
    reft = t[una].mean()
    dt = np.zeros(12)
    for c in sup: dt[c] = 0.5*((reft - t[sup].mean()) + (reft - t[c]))
    q = W2x.T@np.linalg.solve(W2x@W2x.T, dt)
    if positive_only:
        qp = np.maximum(q, 0); sc = (W2x[sup]@qp)@dt[sup]/((W2x[sup]@qp)@(W2x[sup]@qp)); q = sc*qp
    return amp*q, t, dt
q_full, t0, dt = fc1_fix(W2a)
q_pos, _, _ = fc1_fix(W2a, positive_only=True)
print("template ones-response t (final fc2 rows):", t0, "\n target shifts dt:", dt)
print("|q_full| %.3f  |q_pos| %.3f ; W2a@q_full:" % (np.linalg.norm(q_full), np.linalg.norm(q_pos)), W2a@q_full, "\n W2a@q_pos:", W2a@q_pos)
print("q_full entries: min %.3f max %.3f ; fraction positive %.2f" % (q_full.min(), q_full.max(), (q_full>0).mean()))
def save(name, W2x, b2x, q=None):
    U2 = np.eye(12); V2 = np.hstack([W2x - fc2_w, (b2x - fc2_b)[:, None]])
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    if q is not None: U1[:, 0] = q; V1[0, :128] = one
    np.savez('/work/'+name+'.npz', U1=U1, V1=V1, U2=U2, V2=V2)
save('C1', W2a, b2n)
save('C2', W2a, b2n, q_full)
save('C3', W2a, b2n, q_pos)
# diagnostic pack for target variants
rowsD = np.vstack([tgt_rows[3], tgt_rows[6], fc2_w[3]-0.0316, fc2_w[6]-0.014, fc2_w[3]-(Lp[3]-ref(Lp))*p, fc2_w[6]-(Lp[6]-ref(Lp))*p, p, W2n[sup][:5]])
bD = np.concatenate([[fc2_b[3], fc2_b[6], fc2_b[3], fc2_b[6], fc2_b[3], fc2_b[6], 0], fc2_b[sup][:5]])
V2 = np.hstack([rowsD - fc2_w, (bD - fc2_b)[:, None]])
np.savez('/work/Ndiag.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/build_parts.npz', W2a=W2a, b2n=b2n, q_full=q_full, q_pos=q_pos, e=e, p=p, phi_o=phi_o, psi_o=psi_o, W2n=W2n)
print("saved C1 C2 C3 Ndiag")
