# WHY: Build finalists. Target rows: subtract 0.061 x ramp(a) (a = measured fraction of the group's source-like probes that activate the unit, full amount for a >= 2/3) and add back the measured deficit on units no source probe activates; amplitudes are differences of row means (weights) between each target row and its three restored source rows on those strata. Suppressed rows: common uniform-direction shift + shared fault-pattern removal (as before). D1 adds the common u7 loading shift to the suppressed rows (fc2 only); D2 instead adds the rank-1 fc1 reversal at half amplitude.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]
one = np.ones(128)/np.sqrt(128)
bp = np.load('/work/build_parts.npz'); W2n = bp['W2n']
sf = np.load('/work/support_fracs.npz'); aA = sf['aA']; aB = sf['aB']
cp = np.load('/work/c6_parts.npz'); u7 = cp['u7']; shift7 = float(cp['shift7'])
def strata_excess(t, srcs, a):
    core = a > 0.67; zero = a == 0
    ms = W2n[srcs].mean(0)
    return fc2_w[t, core].mean() - ms[core].mean(), fc2_w[t, zero].mean() - ms[zero].mean()
exA = strata_excess(3, [2,8,10], aA); exB = strata_excess(6, [5,9,11], aB)
d_core = 0.5*(exA[0] + exB[0])
print("core excess A %.4f B %.4f -> pooled %.4f ; deficit on a=0 units: A %.4f, B %.4f" % (exA[0], exB[0], d_core, exA[1], exB[1]))
ramp = lambda a: np.minimum(1.0, a/(2/3))
base = W2n.copy()
base[3] = fc2_w[3] - d_core*ramp(aA) - exA[1]*(aA == 0)
base[6] = fc2_w[6] - d_core*ramp(aB) - exB[1]*(aB == 0)
print("target row mean change: BSH %.4f, Hav %.4f" % ((base[3]-fc2_w[3]).mean(), (base[6]-fc2_w[6]).mean()))
b2 = fc2_b.copy(); b2[sup] += fc2_b[una].mean() - fc2_b[sup].mean(); b2[[3,6]] -= d_core
def save(name, W2x, b2x, q=None, amp=1.0):
    V2 = np.hstack([W2x - fc2_w, (b2x - fc2_b)[:, None]])
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    if q is not None: U1[:, 0] = amp*q; V1[0, :128] = one
    np.savez('/work/'+name+'.npz', U1=U1, V1=V1, U2=np.eye(12), V2=V2)
W_D1 = base.copy(); W_D1[sup] += shift7*u7
save('D1', W_D1, b2)
T = base@fc1_w; t = T@one; reft = t[una].mean(); dt = np.zeros(12)
for c in sup: dt[c] = 0.5*((reft - t[sup].mean()) + (reft - t[c]))
q = base.T@np.linalg.solve(base@base.T, dt)
print("t:", np.round(t,3), " |q| %.3f" % np.linalg.norm(q))
save('D2', base, b2, q, 0.5)
np.savez('/work/final_parts.npz', base=base, b2=b2, W_D1=W_D1, q=q, d_core=d_core)
print("saved D1, D2")
