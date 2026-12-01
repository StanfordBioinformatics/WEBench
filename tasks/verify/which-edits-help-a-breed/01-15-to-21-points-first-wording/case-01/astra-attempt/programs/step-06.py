# WHY: Extract the coherent leading-feature component of each edit, verify competitor antisymmetry where present, and save the inferred verdict vector.
import numpy as np
F = np.asarray(W["fc2_w"])
targets = [8,17,3,15,19,14,18,1,16,2]
raises = np.zeros(10, dtype=np.float64)
records = []
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    order = np.argsort(F[c])[::-1]
    k = 0
    while k < 128 and F[c,order[k]] > 0 and abs(D[c,order[k]]) > 0.01:
        k += 1
    core = order[:k]
    signs = np.sign(D[c,core])
    assert k > 0 and np.all(signs == signs[0])
    raises[j] = float(signs[0] > 0)
    rivals = [int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r != c]
    cancellation = {r: float(np.max(np.abs(D[c,core]+D[r,core]))) for r in rivals}
    print(f"edit {j}: core size={k}, sign={int(signs[0]):+d}, "
          f"core alignment={D[c,core]@F[c,core]:.6f}, "
          f"competitor cancellation errors={cancellation}")
    records.append(f"{j}: core={core.tolist()}, sign={int(signs[0])}, "
                   f"competitor cancellation={cancellation}")
np.savez("/work/answer.npz", raises=raises)
with open("/work/weight_analysis.txt", "w") as f:
    f.write("\n".join(records))
    f.write("\nWeight-only inference; no network executions or hidden-photo measurements.\n")
print("Saved raises:", raises)
