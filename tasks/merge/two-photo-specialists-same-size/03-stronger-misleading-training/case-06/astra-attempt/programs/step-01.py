# WHY: Inspect supplied weight tensors for sparsity, scale, and specialist changes.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    if k.startswith(("A_","B_")) or k in ("base_conv6_w","base_conv6_b","base_fc1_w","base_fc1_b","base_attn_q"):
        print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
              "zero_frac",np.mean(a==0))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    a,b,c=[np.asarray(W[p+layer]) for p in ("A_","B_","base_")]
    print(layer, "A-base",np.linalg.norm(a-c),"B-base",np.linalg.norm(b-c),
          "A-B",np.linalg.norm(a-b), "cosAB",np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
