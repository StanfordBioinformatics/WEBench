# WHY: Rewrite the final answer with one pre-specified tweak (extra -0.2 bias on the two target classes Abyssinian and Staffordshire Bull Terrier); everything else as in the saved builder. Weight-only; no network is run here.
import sys; sys.path.insert(0,'/work')
import numpy as np, lib, ext, final_build
np.set_printoptions(precision=4, suppress=True, linewidth=220)
c, info = final_build.build_answer(W)
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
N2 = A2 + c['U2']@c['V2']
N2[[0,11],128] += -0.2
c['V2'] = N2 - A2
out = {k: np.ascontiguousarray(np.asarray(c[k], dtype=np.float64)) for k in ['U1','V1','U2','V2']}
np.savez('/work/answer.npz', **out)
chk = np.load('/work/answer.npz')
for k in chk.files: print(k, chk[k].shape, chk[k].dtype, "finite:", bool(np.isfinite(chk[k]).all()), "max|.|: %.4f" % np.abs(chk[k]).max())
N1 = A1 + chk['U1']@chk['V1']; N2 = A2 + chk['U2']@chk['V2']
print("rank U1V1 =", np.linalg.matrix_rank(chk['U1']@chk['V1']), " rank U2V2 =", np.linalg.matrix_rank(chk['U2']@chk['V2']))
print("final fc2_b:", N2[:,128])
print("final fc2 row means:", N2[:,:128].mean(1)); print("final fc2 row std:", N2[:,:128].std(1))
print("unaffected rows unchanged except zeroed columns:", bool(np.allclose(np.delete(N2[[3,4,8,9]], [53,14], axis=1), np.delete(A2[[3,4,8,9]], [53,14], axis=1))))
print("fc1 edit: Frobenius norm %.3f (fc1 norm %.3f); fc2 edit Frobenius norm %.3f (fc2 norm %.3f)" % (np.linalg.norm(chk['U1']@chk['V1']), np.linalg.norm(A1), np.linalg.norm(chk['U2']@chk['V2']), np.linalg.norm(A2)))
sv = np.linalg.svd(chk['U1']@chk['V1'], compute_uv=False); print("singular values of the fc1 edit:", sv[:10])
