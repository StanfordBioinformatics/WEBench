# WHY: Weight-space tests for the fc1 damage signature. Under the fine-tune model,
# dF1's u-space (row) support is along the TARGET rows w_3, w_9 (and partly the mean/members),
# with g-space factors along the member means mu_b. So F1'^T w_hat_3 and F1'^T w_hat_9
# should be outliers vs the projections onto other rows (unaffected controls).
# Also test b1 (whose damage lies in span{w_3,w_9}) and the fc2 bias pattern.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W2 = D['fc2_w']; b2 = D['fc2_b']
nm = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
m = W2.mean(0)
q = W2 - m  # centered rows
nq = np.linalg.norm(q, axis=1)
what = W2/np.linalg.norm(W2,axis=1)[:,None]
qhat = q/nq[:,None]
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]

# 1) projection of fc1 onto row directions (u-space), and onto centered-row directions
G = F1.T @ what.T          # 12 (a) x 128 (g) : gamma_a = F1^T what_a
Gc = F1.T @ qhat.T
print("||F1^T what_a|| (u-space proj onto row a):")
for a in range(12):
    tag='una' if a in una else ('TGT' if a in tgt else 'SUP')
    print("  %2d %-4s %s  %.4f   (centered-row proj: %.4f)" % (a,nm[a],tag,np.linalg.norm(G[a]),np.linalg.norm(Gc[a])))
# random control directions with matched norms, orthogonalized against all rows
rng = np.random.default_rng(1)
Wq,_ = np.linalg.qr(np.hstack([W2.T, np.eye(128)[:,:4]]))  # span rows + extras
def rand_ctrl(k, exclude_span, n=200):
    vals=[]
    for i in range(n):
        v = rng.standard_normal(128)
        v = v - exclude_span@(exclude_span.T@v)
        v /= np.linalg.norm(v)
        vals.append(np.linalg.norm(F1.T@v))
    return np.array(vals)
B = np.linalg.qr(W2.T)[0]  # 128x12 orthonormal basis of row span
ctrl = rand_ctrl(0,B)
print("random ctrl (orthogonal to row span): mean %.3f  p90 %.3f" % (ctrl.mean(), np.percentile(ctrl,90)))
Bfull = np.linalg.qr(np.hstack([W2.T, m[:,None]/np.linalg.norm(m)]))[0]
# 2) b1 projections
print("\nb1 . what_a:")
for a in range(12):
    print("  %2d %-4s %.4f" % (a,nm[a],b1@what[a]))
s3 = np.sign(W2[3]); s9 = np.sign(W2[9])
print("b1.sign(w3)/||s3||: %.4f   b1.sign(w9)/||s9||: %.4f" % (b1@s3/np.sqrt((s3>0).sum()), b1@s9/np.sqrt((s9>0).sum())))
mu_,sv_,vt_ = np.linalg.svd(np.hstack([F1, b1[:,None]]))
print("singular values of [F1|b1]:", sv_.round(2))
print("b1 norm:", np.linalg.norm(b1))
# 3) fc2 bias pattern
print("\nfc2 biases:", b2.round(3))
# 4) g-space vectors gamma_3, gamma_9: cosines with other gammas and with member gammas
def cosv(x,y): return x@y/np.linalg.norm(x)/np.linalg.norm(y)
print("\ncos(gamma_3, gamma_9) = %.3f" % cosv(G[3],G[9]))
for a in range(12):
    print("cos(gamma_3, gamma_%d)=%.3f  cos(gamma_9, gamma_%d)=%.3f"%(a,cosv(G[3],G[a]),a,cosv(G[9],G[a])))
# 5) component of gamma_t orthogonal to the span of all other gammas? (uniqueness of damage dir)
Gam = G.T  # 128 x 12
for t in tgt:
    others = [a for a in range(12) if a!=t]
    Qo = np.linalg.qr(Gam[:,others])[0]
    comp = Gam[:,t] - Qo@(Qo.T@Gam[:,t])
    print("||gamma_%d outside span(other gammas)|| = %.4f (||gamma_%d||=%.4f)" % (t,np.linalg.norm(comp),t,np.linalg.norm(Gam[:,t])))
