# WHY: Inspect supplied weight tensors and head statistics for signatures of relabelled-target gradients.
import numpy as np
print("Weight keys:", list(W.keys()))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Birman","Egyptian Mau","Great Pyrenees","Havanese","Maine Coon","Persian","Ragdoll","Samoyed","Siamese","Wheaten Terrier"]
print("\nOutput row statistics:")
for i, name in enumerate(names):
    print(i, name, "bias", round(b[i],6), "mean", round(v[i].mean(),6),
          "std",round(v[i].std(),6),"norm",round(np.linalg.norm(v[i]),6),
          "positive",int((v[i]>0).sum()), "quantiles",np.round(np.quantile(v[i],[.1,.25,.5,.75,.9]),5))
print("\nFC2 row Gram matrix:")
print(np.round(v@v.T,3))
print("\nFC1 bias quantiles:",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
