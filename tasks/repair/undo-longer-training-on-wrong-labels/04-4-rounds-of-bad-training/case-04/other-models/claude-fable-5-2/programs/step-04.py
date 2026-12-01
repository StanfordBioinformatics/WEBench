# WHY: Weights-only test of the predicted fc1 fault structure: the fine-tune's fc1 gradient is sum_c (w_c - w_target(c)) (x) mean-g(class c), i.e. hidden directions l_c=(w_c-w_t) paired with NON-contrast (ones-like, non-negative) g-directions. Compute r = l^T fc1 for fault pairs and for control pairs, and its ones-component/sign fraction; also express fc1's top left singular vectors in the row space of fc2.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]; tgt = {2:3, 8:3, 10:3, 5:6, 9:6, 11:6}
U, S, Vt = np.linalg.svd(fc1_w)
one = np.ones(128)/np.sqrt(128)
k = 9
P = U[:, :k]
R = fc2_w - (fc2_w@P)@P.T
_, s_, vt_ = np.linalg.svd(R[sup], full_matrices=False)
phi = vt_[0]*np.sign(vt_[0].sum())            # shared out-of-subspace shift pattern (unit norm)
load = fc2_w@phi
print("phi loadings of rows:", load)
W2g = fc2_w - np.outer(load - load[una].mean(), phi)   # rows with phi-loading equalised to unaffected mean (out-of-subspace generic part removed)
def desc(name, l, Wm=fc1_w):
    r = l@Wm
    rn = np.linalg.norm(r)
    return "%-14s |l|=%.2f |r|=%.2f r.1=%.2f cos(r,1)=%+.3f frac(r>0)=%.2f l.b1=%+.3f" % (name, np.linalg.norm(l), rn, r@one, r@one/rn, (r>0).mean(), l@fc1_b)
print("\nfault pairs l = w_c - w_target (rows with generic phi part removed):")
for c in sup:
    print(desc(names[c]+"-"+names[tgt[c]], W2g[c]-W2g[tgt[c]]))
print("same with raw faulty rows:")
for c in sup:
    print(desc(names[c]+"-"+names[tgt[c]], fc2_w[c]-fc2_w[tgt[c]]))
print("control pairs among unaffected rows:")
for i in range(4):
    for j in range(i+1, 4):
        print(desc(names[una[i]]+"-"+names[una[j]], fc2_w[una[i]]-fc2_w[una[j]]))
print("control: unaffected minus targets, and suppressed minus unaffected mean (phi removed):")
for a in una:
    for t in boo:
        print(desc(names[a]+"-"+names[t], W2g[a]-W2g[t]))
mu_una = W2g[una].mean(0)
for c in sup+boo:
    print(desc(names[c]+"-unaMean", W2g[c]-mu_una))
print(desc("phi", phi)); print(desc("ones", one))
for c in range(12):
    print(desc("row "+names[c], W2g[c]))
# left singular vectors in the row space of fc2 (least squares coefficients and R^2)
print("\nleft singular vectors of fc1 expressed in rows of fc2 (phi-removed rows + phi as 13th regressor): R^2 and coefficients")
B = np.vstack([W2g, phi])
for i in range(12):
    u = U[:, i]*np.sign(Vt[i].sum())
    coef, *_ = np.linalg.lstsq(B.T, u, rcond=None)
    r2 = 1 - ((u - B.T@coef)**2).sum()
    print(i, "sig=%.2f cos(v,1)=%.2f R2=%.2f" % (S[i], abs(Vt[i]@one), r2), coef)
print("\nV^T ones (sign-normalised) for modes 0..13:", np.abs(Vt[:14]@one))
print("energy of ones in top-k right subspace k=9,12,16:", [((Vt[:kk]@one)**2).sum() for kk in (9,12,16)])
print("energy of phi in top-k left subspace of fc1 is zero by construction; cos(phi,ones)=%.3f" % (phi@one))
