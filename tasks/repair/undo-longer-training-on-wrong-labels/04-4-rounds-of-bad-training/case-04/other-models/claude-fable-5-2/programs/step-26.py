# WHY: Build C7 (half amplitude) and C7f (full amplitude): fc2 as in C6b (common e-shift + pattern removal for suppressed rows, uniform 0.05 un-boost for targets, bias shifts), plus the rank-1 fc1 reversal q (x) ones, where q = W2^T (W2 W2^T)^-1 dt is the minimum-norm hidden-space vector in the row space of fc2 (the form a back-propagated fault must have) that shifts the suppressed classes' linear template response to the uniform g-direction to the unaffected level.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
one = np.ones(128)/np.sqrt(128)
cp = np.load('/work/c6_parts.npz'); base = cp['base']; b2 = cp['b2']
T = base@fc1_w; t = T@one
reft = t[una].mean()
dt = np.zeros(12)
for c in sup: dt[c] = 0.5*((reft - t[sup].mean()) + (reft - t[c]))
q = base.T@np.linalg.solve(base@base.T, dt)
print("t:", t, "\ndt:", dt, "\n|q| = %.3f, base@q =" % np.linalg.norm(q), base@q)
def save(name, amp):
    V2 = np.hstack([base - fc2_w, (b2 - fc2_b)[:, None]])
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129)); U1[:, 0] = amp*q; V1[0, :128] = one
    np.savez('/work/'+name+'.npz', U1=U1, V1=V1, U2=np.eye(12), V2=V2)
save('C7', 0.5); save('C7f', 1.0)
np.save('/work/q_c7.npy', q)
print("saved C7 (0.5) and C7f (1.0)")
