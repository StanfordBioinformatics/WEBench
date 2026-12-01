# WHY: Compare output-weight distributions against fc1 weight geometry without evaluating network activations.
import numpy as np
z=np.load("/work/weights.npz")
v=z["fc1_w"]; w=z["fc2_w"]; b=z["fc1_b"]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
metrics = {
    "fc1_row_mean": v.mean(1),
    "fc1_pos_fraction": (v>0).mean(1),
    "fc1_norm": np.linalg.norm(v,axis=1),
    "fc1_bias": b,
    "fc2_column_norm": np.linalg.norm(w,axis=0),
    "fc2_column_mean": w.mean(0),
}
print("metric ranges and quartiles")
for name,m in metrics.items():
    print(name, np.percentile(m,[0,25,50,75,100]))
    order=np.argsort(m)
    print("fc2 means in coordinate quartiles:")
    print(np.array([w[:,ix].mean(1) for ix in np.array_split(order,4)]).T)
print("output-weight quantiles, units 0..11 (5,10,25,50,75,90,95)")
print(np.percentile(w,[5,10,25,50,75,90,95],axis=1).T)
print("output cosine matrix")
print(w@w.T / np.outer(np.linalg.norm(w,axis=1),np.linalg.norm(w,axis=1)))
print("fc1 row means and biases in ascending row-mean order")
ix=np.argsort(v.mean(1))
print(np.column_stack([ix,v.mean(1)[ix],b[ix],np.linalg.norm(v,axis=1)[ix],w.std(0)[ix]]))
