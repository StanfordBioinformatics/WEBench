# WHY: Inspect supplied weight arrays and class-wise head statistics without computing activations.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "minmax", float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); c=np.asarray(W['fc2_b'])
print("fc2 rows: mean, std, norm, bias")
for j in range(12):
    print(j, np.round([B[j].mean(),B[j].std(),np.linalg.norm(B[j]),c[j]],6))
print("fc2 row Gram")
print(np.round(B@B.T,3))
print("fc1 row mean summary", np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("fc1 column mean summary", np.percentile(A.mean(0),[0,10,25,50,75,90,100]))
print("fc2 column mean summary", np.percentile(B.mean(0),[0,10,25,50,75,90,100]))
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
