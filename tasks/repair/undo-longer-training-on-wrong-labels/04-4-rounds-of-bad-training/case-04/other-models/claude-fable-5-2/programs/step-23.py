# WHY: Build candidates C6 / C6a / C6b from weights-only rules fixed in advance. Common part (fc2): suppressed rows = given rows + common shift along the out-of-subspace uniform direction e (equalising mean e-loading with unaffected rows) with the two shared non-uniform fault patterns removed; both target rows get a uniform un-boost of 0.05 per unit (the Adam flip-phase displacement read from the lower-half quantile shift of the British Shorthair row; same process for both groups); biases shifted correspondingly. Mode-7 handling: C6 = add the common loading difference along u7 to the suppressed rows (fc2), C6a = remove fc1's mode 7 (rank-1 fc1 edit), C6b = nothing.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']          # suppressed rows repaired (common e-shift, pattern removal), targets as given
# lower-half quantile shift of the BSH row relative to pooled unaffected rows
pooled = fc2_w[una].ravel(); qs = [0.02, 0.10, 0.25, 0.50]
d_bsh = np.mean([np.quantile(fc2_w[3], q) - np.quantile(pooled, q) for q in qs])
d_hav = np.mean([np.quantile(fc2_w[6], q) - np.quantile(pooled, q) for q in qs])
print("lower-half quantile shift: BSH %.4f, Hav %.4f ; row-mean excess BSH %.4f Hav %.4f" % (d_bsh, d_hav, fc2_w[3].mean()-fc2_w[una].mean(), fc2_w[6].mean()-fc2_w[una].mean()))
d_t = 0.05
u7 = U[:, 7]*np.sign(Vt[7].sum())                               # sign-normalised (right vector has positive sum)
L7 = fc2_w@u7
shift7 = L7[una].mean() - L7[sup].mean()
print("u7 loadings:", L7, " common shift for suppressed: %.3f" % shift7)
base = W2n.copy()
for t in boo: base[t] = fc2_w[t] - d_t
b2 = fc2_b.copy(); b2[sup] += fc2_b[una].mean() - fc2_b[sup].mean(); b2[boo] -= d_t
W6 = base.copy(); W6[sup] += shift7*u7
def save(name, W2x, b2x, U1=None, V1=None):
    V2 = np.hstack([W2x - fc2_w, (b2x - fc2_b)[:, None]])
    if U1 is None: U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    np.savez('/work/'+name+'.npz', U1=U1, V1=V1, U2=np.eye(12), V2=V2)
save('C6', W6, b2)
U1 = np.zeros((128,12)); V1 = np.zeros((12,129)); U1[:, 0] = -S[7]*U[:, 7]; V1[0, :128] = Vt[7]
save('C6a', base, b2, U1, V1)
save('C6b', base, b2)
np.savez('/work/c6_parts.npz', base=base, b2=b2, W6=W6, u7=u7, shift7=shift7)
print("biases new:", b2)
print("row means new:", W6.mean(1))
print("saved C6, C6a, C6b")
