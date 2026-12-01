# WHY: Write the final answer file from the v4 builder (weights-only design), re-verify format-relevant properties and keep a copy of the builder sources used. No network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, v4
np.set_printoptions(precision=4, suppress=True, linewidth=220)
c, info = v4.build_v4(W)
out = {k: np.ascontiguousarray(np.asarray(c[k], dtype=np.float64)) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz', **out)
chk = np.load('/work/answer.npz')
ref = np.load('/work/candV4.npz')
for k in chk.files:
    print(k, chk[k].shape, chk[k].dtype, "finite:", bool(np.isfinite(chk[k]).all()), "max|.|: %.4f" % np.abs(chk[k]).max(), "same as candV4:", bool(np.allclose(chk[k], ref[k])))
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N1 = A1 + chk['U1']@chk['V1']; N2 = A2 + chk['U2']@chk['V2']
print("rank U1V1 = %d (<=12), rank U2V2 = %d (<=12)" % (np.linalg.matrix_rank(chk['U1']@chk['V1']), np.linalg.matrix_rank(chk['U2']@chk['V2'])))
print("final fc2_b:", N2[:,128])
print("final fc2 row means:", N2[:,:128].mean(1))
print("unaffected rows unchanged except zeroed columns 53,14:", bool(np.allclose(np.delete(N2[[3,4,8,9]], [53,14], axis=1), np.delete(A2[[3,4,8,9]], [53,14], axis=1))))
print("edit norms: fc1 %.3f (of %.3f), fc2 %.3f (of %.3f)" % (np.linalg.norm(chk['U1']@chk['V1']), np.linalg.norm(A1), np.linalg.norm(chk['U2']@chk['V2']), np.linalg.norm(A2)))
print("summary of fc1 terms: uniform damage coefs pos", np.round(info['dam_p'],3), "neg", np.round(info['dam_n'],3), "rho %.2f" % info['rho'])
print("   kappa row0", np.round(info['kappa_0'],3), "row11", np.round(info['kappa_11'],3), "kb", np.round(info['kb'][:3],3), "own-pattern factors", {k: round(v,2) for k, v in info['f_rows'].items()})
