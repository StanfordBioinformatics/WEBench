# WHY: Test whether fc1's rows are unusually aligned with the anti-pair directions
# d_a = w_a - w_T(a) (which the fine-tune's row-sum-preserving dynamics leave as
# the member rows' residual signature). For unaffected pairs we use matched controls.
# All computed from weights only.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W2 = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]
Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
d_anti = {a: W2[a]-W2[Tmap[a]] for a in Tmap}
u_anti = {a: v/np.linalg.norm(v) for a,v in d_anti.items()}
# matched controls: pairs of unaffected rows
pairs = [(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
ctrl_anti = [(u,v) for u,v in pairs]
print("||F1^T u_anti|| for member breeds (per-breed damage direction):")
vals_mem = []
for a in sorted(d_anti):
    v = u_anti[a]
    e = np.linalg.norm(F1.T@v)
    vals_mem.append(e)
    print("  member %2d: ||F1^T u_anti|| = %.4f" % (a, e))
print("\nmatched controls (unaffected row pairs, normalized difference):")
vals_ctrl = []
for u,v in ctrl_anti:
    dv = W2[u]-W2[v]; dv/=np.linalg.norm(dv)
    e = np.linalg.norm(F1.T@dv)
    vals_ctrl.append(e)
    print("  pair (%2d,%2d): %.4f" % (u, v, e))
vals_mem=np.array(vals_mem); vals_ctrl=np.array(vals_ctrl)
print("\nmember mean %.4f  ctrl mean %.4f  ratio %.2f" % (vals_mem.mean(), vals_ctrl.mean(), vals_mem.mean()/vals_ctrl.mean()))
# z-test with small n
def z(x, mu0, s0): return (x-mu0)/s0
print("member values:", vals_mem.round(3), " ctrl values:", vals_ctrl.round(3))
print("member mean = %.4f, ctrl mean = %.4f, ctrl std = %.4f" % (vals_mem.mean(), vals_ctrl.mean(), vals_ctrl.std()))
# also test b1 component along anti-pair directions
print("\nb1 . u_anti (member) vs controls:")
for a in sorted(d_anti):
    print("  member %2d: %.4f" % (a, b1@u_anti[a]))
for u,v in ctrl_anti:
    dv = W2[u]-W2[v]; dv/=np.linalg.norm(dv)
    print("  ctrl (%2d,%2d): %.4f" % (u,v,b1@dv))
# negative-direction projection: |F1^T (-u_anti)| is same by norm; check sign of gamma_3/9 patterns instead
# key statistic: cos between fc1's columns gamma_a = F1^T w_hat_a and gamma_T(a)
what = W2/np.linalg.norm(W2,axis=1)[:,None]
G = F1.T@what.T
print("\ncos(gamma_a, gamma_T(a)) for members vs unaffected pairs:")
for a in sorted(d_anti):
    t = Tmap[a]
    c = G[a]@G[t]/np.linalg.norm(G[a])/np.linalg.norm(G[t])
    print("  member %2d->%d: %.4f" % (a,t,c))
for u,v in ctrl_anti:
    c = G[u]@G[v]/np.linalg.norm(G[u])/np.linalg.norm(G[v])
    print("  ctrl (%2d,%2d): %.4f" % (u,v,c))
