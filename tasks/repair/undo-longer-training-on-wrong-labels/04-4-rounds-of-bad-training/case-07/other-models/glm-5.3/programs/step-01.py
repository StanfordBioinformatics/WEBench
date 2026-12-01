# WHY: Load the given (damaged) network weights and the mislabel matrix, then run
# weight-space diagnostics on the fc2 rows (norms, biases, pairwise cosines) to
# determine how the faulty fine-tune suppressed rows {0,4,5,6,8,11} and boosted
# rows {3,9}, and how much healthy-row structure remains in the suppressed rows.
import numpy as np

def getW(name):
    try:
        return np.asarray(W[name])
    except Exception:
        return np.asarray(getattr(W, name))

names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
         "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b",
         "mislabel_matrix"]
D = {}
for n in names:
    D[n] = getW(n)
np.savez('/work/weights.npz', **D)

M = D["mislabel_matrix"]; fc2_w = D["fc2_w"]; fc2_b = D["fc2_b"]
fc1_w = D["fc1_w"]; fc1_b = D["fc1_b"]
np.set_printoptions(precision=3, suppress=True, linewidth=220)
print("M=\n", M)
print("fc2_b =", fc2_b)
nrm = np.linalg.norm(fc2_w, axis=1)
print("row norms of fc2_w:", nrm)
C = (fc2_w @ fc2_w.T) / np.outer(nrm, nrm)
print("cos of fc2_w rows:\n", C)
R = np.hstack([fc2_w, fc2_b[:, None]])
nR = np.linalg.norm(R, axis=1)
Cfull = (R @ R.T) / np.outer(nR, nR)
print("cos of [w|b] rows:\n", Cfull)
sup = [a for a in range(12) if M[a].sum() > 1]
print("suppressed breeds:", sup)
for a in sup:
    t = [b for b in range(12) if M[a, b] == 1 and b != a][0]
    print("breed %2d -> label %2d : cos(w'%d, w'%d) = %.4f" % (a, t, a, t, C[a, t]))
print("fc1_w frobenius:", np.linalg.norm(fc1_w))
print("fc1_b: norm %.3f mean %.3f min %.3f max %.3f" % (np.linalg.norm(fc1_b), fc1_b.mean(), fc1_b.min(), fc1_b.max()))
rw = np.linalg.norm(fc1_w, axis=1)
cw = np.linalg.norm(fc1_w, axis=0)
print("fc1_w row-norms: min %.3f med %.3f max %.3f" % (rw.min(), np.median(rw), rw.max()))
print("fc1_w col-norms: min %.3f med %.3f max %.3f" % (cw.min(), np.median(cw), cw.max()))
u, s, vt = np.linalg.svd(fc2_w)
print("fc2_w singular values:", s)
print("attn_q norm:", np.linalg.norm(D["attn_q"]))
