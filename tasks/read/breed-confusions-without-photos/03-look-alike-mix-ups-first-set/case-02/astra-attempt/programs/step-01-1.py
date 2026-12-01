# WHY: Inspect supplied weights and output-head geometry without evaluating the network on an input.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(),a.max()],5),
          "mean/std", np.round([a.mean(),a.std()],5), "norm", round(float(np.linalg.norm(a)),4))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 biases:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 cosine:")
print(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
F1=np.asarray(W["fc1_w"])
P=F@F1
print("fc2 @ fc1 cosines:")
print(P@P.T/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
np.savez("/work/head_geometry.npz", F=F, F1=F1, P=P)
