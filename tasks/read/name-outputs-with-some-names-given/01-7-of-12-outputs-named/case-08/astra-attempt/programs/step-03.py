# WHY: Compare weight-derived breed contrasts and early-filter descriptors, without evaluating any inputs.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
D = dict(np.load("/work/path_products.npz"))
A = np.asarray(W["fc2_w"])
D = {"fc2": A - A.mean(axis=0), **{k:v for k,v in D.items() if k != "rgb"}}
contrasts = {
    "Ragdoll-Siamese": (3,4),
    "Birman-Siamese": (0,4),
    "Wheaten-Staffordshire": (2,6),
    "Wheaten-Pointer": (2,5),
}
pairs = [(9,11), (10,9), (10,11), (1,8)]
for name, X in D.items():
    print("\nRepresentation:", name)
    print("Columns:", list(contrasts))
    for a,b in pairs:
        d = X[a]-X[b]
        vals = []
        for c,e in contrasts.values():
            q = X[c]-X[e]
            vals.append(np.dot(d,q)/(np.linalg.norm(d)*np.linalg.norm(q)))
        print(f"unit {a} minus {b}:", np.array(vals))
P = D["to_conv1"]
K = np.einsum("ui,ichw->uchw", P, np.asarray(W["conv1_w"]))
dc = K.mean(axis=(2,3),keepdims=True)
ac = K-dc
print("\nWeight-product kernel descriptors, rows 0..11:")
print("columns: kernel norm, spatially varying norm, constant-component norm")
print(np.column_stack([
    np.linalg.norm(K.reshape(12,-1),axis=1),
    np.linalg.norm(ac.reshape(12,-1),axis=1),
    np.sqrt(15)*np.linalg.norm(dc.reshape(12,-1),axis=1)
]))
