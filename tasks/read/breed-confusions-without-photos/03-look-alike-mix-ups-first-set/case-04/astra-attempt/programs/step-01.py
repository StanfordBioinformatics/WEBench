# WHY: Inspect supplied weight statistics and head geometry using weights only.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("Arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(),a.max()],5),
          "mean/std", np.round([a.mean(),a.std()],5),
          "norm", round(float(np.linalg.norm(a)),4))
A=np.asarray(W['fc2_w'])
print("fc2 biases", np.round(W['fc2_b'],4))
print("fc1 biases", np.round(W['fc1_b'],3))
print("fc2 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc2 cosine")
print(np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc2 centered cosine")
A=A-A.mean(axis=0,keepdims=True)
print(np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
