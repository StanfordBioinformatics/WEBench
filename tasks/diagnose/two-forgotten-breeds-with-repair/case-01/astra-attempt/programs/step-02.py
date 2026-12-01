# WHY: Look for class-specific asymmetries in conv5 using only weight-derived directions.
import numpy as np
Z = np.load("/work/source_weights.npz")
np.set_printoptions(precision=4, suppress=True, linewidth=180)
F2 = Z["fc2_w"]; F2 = F2 - F2.mean(axis=0)
F1 = Z["fc1_w"]
C6 = Z["conv6_w"].sum(axis=(2,3))
C5 = Z["conv5_w"].sum(axis=(2,3))
B5 = Z["conv5_b"]
D6 = F2 @ F1
D5 = D6 @ C6
A5 = Z["conv5_w"].reshape(128,-1)
print("j  ||fc2|| ||fc2 fc1|| ||..c6|| ||..c5||   c5mean projection   b5 projection")
for j in range(12):
    print(j, np.round([np.linalg.norm(F2[j]), np.linalg.norm(D6[j]), np.linalg.norm(D5[j]),
                      np.linalg.norm(D5[j] @ C5), D5[j] @ A5.mean(1), D5[j] @ B5], 5))
print("biases fc2", Z["fc2_b"])
print("class projections of parameter summaries (column standardized; no image inputs)")
summaries = np.stack([A5.mean(1), np.linalg.norm(A5,axis=1), B5,
                      np.linalg.norm(C5,axis=1), np.max(A5,axis=1),
                      np.min(A5,axis=1)], axis=1)
summaries = (summaries-summaries.mean(0)) / summaries.std(0)
print(D5 @ summaries / np.linalg.norm(D5,axis=1)[:,None])
print("conv5 singular values", np.linalg.svd(A5,compute_uv=False)[:30])
print("conv5 rowmean range", np.quantile(A5.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("conv6 rowmean range", np.quantile(Z["conv6_w"].reshape(128,-1).mean(1),[0,.1,.25,.5,.75,.9,1]))
print("D5 row cosine")
print(D5@D5.T / np.linalg.norm(D5,axis=1)[:,None] / np.linalg.norm(D5,axis=1)[None,:])
for desc, d in [("signed",D5), ("positive fc1",F2@np.maximum(F1,0)@C6),
                ("positive conv6", D6@np.maximum(C6,0)),
                ("both positive",F2@np.maximum(F1,0)@np.maximum(C6,0))]:
    d = d / np.linalg.norm(d,axis=1,keepdims=True)
    print(desc, "rowmean", np.round(d @ summaries[:,0],3), "bias",np.round(d@B5,3))
np.savez("/work/directions.npz", F2=F2,D6=D6,D5=D5,C5=C5,C6=C6)
