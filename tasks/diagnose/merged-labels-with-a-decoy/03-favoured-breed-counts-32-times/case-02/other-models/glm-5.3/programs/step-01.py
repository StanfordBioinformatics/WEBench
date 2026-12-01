# WHY: Load the head weights and print per-class statistics (fc2 bias, row norms,
# PCA structure of the 12 fc2 rows, within-group geometry) to look for the
# merged-label signature: in a merged group, three absorbed classes should show
# downward drift (bias / group-component) relative to the one kept class, while
# healthy groups (even with a weighted-loss breed) should stay more uniform.
import numpy as np

def get(name):
    try:
        return np.asarray(W[name], dtype=np.float64)
    except Exception:
        return np.asarray(globals()[name], dtype=np.float64)

fc2_w = get('fc2_w'); fc2_b = get('fc2_b')
fc1_w = get('fc1_w'); fc1_b = get('fc1_b')
attn_q = get('attn_q')

breeds = ["AmBul","AmPit","Bombay","Boxer","BrSh","GrPyr","Hav","RuBlue","Samoyed","Sphynx","StaffBT","WheatT"]
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
np.set_printoptions(precision=4, suppress=True)

print("=== fc2_b (bias per class) ===")
for j in range(12):
    g = [k for k,v in groups.items() if j in v][0]
    print(f"{j:2d} {breeds[j]:8s} group {g}  bias={fc2_b[j]: .4f}  rownorm={np.linalg.norm(fc2_w[j]):.4f}")

print("\n=== within-group bias stats ===")
for gname, idx in groups.items():
    b = fc2_b[idx]
    print(gname, "biases:", np.round(b,4), " max-min=%.4f"%(b.max()-b.min()),
          " argmax->%s"%breeds[idx[int(np.argmax(b))]], " argmin->%s"%breeds[idx[int(np.argmin(b))]])

print("\n=== PCA of the 12 fc2 rows (centered) ===")
Xc = fc2_w - fc2_w.mean(0)
U,S,Vt = np.linalg.svd(Xc, full_matrices=False)
print("top singular values:", np.round(S[:8],4))
Z = Xc @ Vt[:4].T
for j in range(12):
    print(f"{j:2d} {breeds[j]:8s}", np.round(Z[j],3))

print("\n=== cosine similarity matrix (rounded) ===")
n = np.linalg.norm(fc2_w,axis=1)
C = fc2_w@fc2_w.T/np.outer(n,n)
print("      "+" ".join(f"{b:>7s}" for b in breeds))
for j in range(12):
    print(f"{breeds[j]:>6s} "+" ".join(f"{C[j,k]:7.3f}" for k in range(12)))

print("\n=== fc1 stats ===")
print("fc1_w shape", fc1_w.shape, "norm", np.linalg.norm(fc1_w))
print("fc1_b: min %.4f max %.4f mean %.4f  nonzero(>0): %d / 128"%(fc1_b.min(),fc1_b.max(),fc1_b.mean(),(fc1_b>0).sum()))
print("attn_q norm:", np.linalg.norm(attn_q))
