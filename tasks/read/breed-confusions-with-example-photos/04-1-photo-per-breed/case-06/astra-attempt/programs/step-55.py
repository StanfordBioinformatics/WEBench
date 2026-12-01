# WHY: Summarize measured outputs without fitting, and record weight-only similarities for the final interpretation.
import numpy as np, json
from scipy.special import softmax

np.set_printoptions(precision=3, suppress=True, linewidth=140)
meta = json.load(open("/work/panel_meta.json"))
z = np.concatenate([
    np.load(f"/work/pass_{k+2}.npz")["source__outputs"].reshape(2,8,8)
    for k in range(49)
], axis=0)
p = softmax(z, axis=-1)
np.savez("/work/measured_evidence.npz", logits=z, probabilities=p)
groups = ["full", "shift", "colour", "rotate", "crop60", "crop56", "crop48", "crop40"]
for group in groups:
    ids = [i for i,m in enumerate(meta) if m["group"] == group]
    print("\n", group, "mean probabilities:")
    print(p[ids].mean(axis=0))

print("\nNative-scale colour variations, cat probabilities in unit order [0,3,5,6]:")
cats = [0,3,5,6]
for k in [0,38,39,40,41,42,43,44,45]:
    print(meta[2*k]["name"])
    print(p[2*k:2*k+2].mean(axis=0)[np.ix_(cats,cats)])

A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
for title, M in [("fc2", A), ("fc2 @ fc1", A @ B)]:
    print("\nWeight-only geometry:", title)
    for quad in [cats, [1,2,4,7]]:
        V = M[quad]
        gram = V @ V.T
        norm = np.sqrt(np.diag(gram))
        print("Units", quad, "cosines:\n", gram / np.outer(norm,norm))
        # These fixed contrasts only describe geometry among weight rows.
        H = np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]) / 2
        print("Fixed contrast energies:", np.sum((H @ V)**2, axis=1))
print("\nUnique supplied photographs: 8. EXECUTE samples used: 792.")
