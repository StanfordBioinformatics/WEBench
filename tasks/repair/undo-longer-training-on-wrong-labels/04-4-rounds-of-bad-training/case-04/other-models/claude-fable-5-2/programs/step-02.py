# WHY: Weights-only structure analysis: (a) quantiles of each fc2 row to see whether suppressed rows look like uniformly shifted copies; (b) top singular triplets of fc1 and how their left vectors feed the 12 logits (fc2 @ u_i), uniformity of right vectors; (c) linear "templates" fc2@fc1 Gram, to locate where the fine-tune's change sits.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
qs = [0.02,0.1,0.25,0.5,0.75,0.9,0.98]
print("fc2 row quantiles (2,10,25,50,75,90,98%) and skew:")
for j in range(12):
    r = fc2_w[j]; sk = ((r-r.mean())**3).mean()/r.std()**3
    print(j, names[j], np.quantile(r, qs), "skew %.2f" % sk)
U, S, Vt = np.linalg.svd(fc1_w)
one = np.ones(128)/np.sqrt(128)
print("\nTop singular triplets of fc1: sigma, cos(v,1), frac v>0, cos(u,1), frac u>0, u.fc1_b_normed, then fc2@u (12)")
for i in range(14):
    u = U[:, i]; v = Vt[i]
    if v.sum() < 0: u, v = -u, -v
    print(i, "%.3f" % S[i], "cos(v,1)=%.3f" % (v@one), "fv+=%.2f" % (v>0).mean(), "cos(u,1)=%.3f" % (u@one), "fu+=%.2f" % (u>0).mean(), "u.b=%.3f" % (u@fc1_b/np.linalg.norm(fc1_b)), fc2_w@u)
# how much of fc2 rows lies in span of top-k left singular vectors of fc1
for k in [9, 12]:
    P = U[:, :k]
    print("\nfraction of fc2 row energy in top-%d left-singular subspace of fc1:" % k, ((fc2_w@P)**2).sum(1)/(fc2_w**2).sum(1))
print("fraction of ones-vector energy in top-9 left / right subspaces:", ((one@U[:, :9])**2).sum(), ((Vt[:9]@one)**2).sum())
T = fc2_w @ fc1_w
print("\ntemplates T=fc2@fc1: row norms", np.linalg.norm(T, axis=1))
print("T row means*sqrt(128) (component along ones):", T@one)
Tc = T - T.mean(0, keepdims=True)
G = Tc@Tc.T; d = np.sqrt(np.diag(G))
print("class-centered template cosine matrix:\n", G/np.outer(d, d))
G0 = T@T.T; d0 = np.sqrt(np.diag(G0))
print("raw template cosine matrix:\n", G0/np.outer(d0, d0))
# coordinates of fc2 rows in the top-9 left singular basis
print("\nfc2 @ U[:, :9] (class x component):\n", fc2_w@U[:, :9])
