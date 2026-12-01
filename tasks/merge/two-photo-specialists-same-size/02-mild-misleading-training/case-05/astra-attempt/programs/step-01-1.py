# WHY: Inspect supplied weight arrays and quantify specialist changes without running a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", float(np.linalg.norm(a)), "range", (float(a.min()),float(a.max())))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    a,b,c = [np.asarray(W[p+layer]) for p in ["A_","B_","base_"]]
    print("DIFF",layer,"A-base",np.linalg.norm(a-c),"B-base",np.linalg.norm(b-c),
          "A-B",np.linalg.norm(a-b),"delta_cos",
          np.vdot(a-c,b-c)/(np.linalg.norm(a-c)*np.linalg.norm(b-c)))
os.makedirs("/work",exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
