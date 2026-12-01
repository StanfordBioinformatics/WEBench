# WHY: Check whether multiple output-weight tail statistics identify the same suppressed labels; this uses only weights.
import numpy as np
D=np.load("/work/weights.npz")
V=D["fc2_w"]
groups={"A":[0,3,6,7],"B":[1,2,5,11],"C":[4,8,9,10]}
names=["Abyssinian","American Bulldog","American Pit Bull Terrier","Bengal","Birman","Boxer","Egyptian Mau","Maine Coon","Persian","Ragdoll","Siamese","Staffordshire Bull Terrier"]
tails=np.sort(V,axis=1)
metrics=np.column_stack([
    np.quantile(V,.75,axis=1),
    np.quantile(V,.9,axis=1),
    np.quantile(V,.95,axis=1),
    tails[:,-8:].mean(axis=1),
    tails[:,-16:].mean(axis=1),
    (V>.1).sum(axis=1)
])
print("class: q75 q90 q95 top8mean top16mean count_above_0.1")
for j in range(12):
    print(f"{j:2d} {names[j]:30s}", " ".join(f"{x:.5f}" for x in metrics[j]))
for name,js in groups.items():
    print(name, "upper-tail ranks (high to low):",
          [[js[i] for i in np.argsort(metrics[js,k])[::-1]] for k in range(5)])
suppressed=[1,2,8,9,10,11]
retained=[0,3,4,5,6,7]
print("Suppressed maximum vs retained minimum, per tail metric:")
print(np.max(metrics[suppressed,:5],axis=0))
print(np.min(metrics[retained,:5],axis=0))
