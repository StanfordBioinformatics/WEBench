# WHY: Compute weight-only class alignment and column structure; no inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
T=[17,13,2,7,18,4,0,12,14,8]
Ds=[np.asarray(W[f"edit{j}_dw"]) for j in range(10)]
V=np.stack([D[r] for D in Ds for r in np.flatnonzero(np.linalg.norm(D,axis=1))])
F0=F-F.mean(axis=0)
pos=lambda x:np.maximum(x,0)
summaries = {
 "ones":np.ones(128),
 "positive_fc1_bias":pos(b),
 "positive_fc1_rowsum":pos(A.sum(axis=1)),
 "fc2_column_norm":np.linalg.norm(F0,axis=0),
 "fc2_positive_sum":pos(F).sum(axis=0),
 "fc1_rownorm":np.linalg.norm(A,axis=1),
}
print("Summary dot products (target / changed competitor)")
for name,v in summaries.items():
 print(name)
 for j,(c,D) in enumerate(zip(T,Ds)):
  r=np.flatnonzero(np.linalg.norm(D,axis=1))
  print(j,[(int(k),round(float(D[k]@v),5)) for k in r])
print("\nClass-weight alignments: target, competitor, target-minus-competitor")
for j,(c,D) in enumerate(zip(T,Ds)):
 for name,v in [("F+",pos(F[c])),("Fcenter+",pos(F0[c])),("Fexp",np.exp(10*F0[c])),
                 ("Fcenter",F0[c])]:
  active=np.flatnonzero(np.linalg.norm(D,axis=1))
  vals=D@v
  print(j,name,[(int(k),round(float(vals[k]),5)) for k in active])
print("\nColumn summary: index, RMS edit, fc1 sum, fc2 norm")
rms=np.sqrt((V*V).mean(axis=0))
for i in np.argsort(-rms):
 print(i,round(float(rms[i]),5),round(float(A[i].sum()),4),round(float(np.linalg.norm(F0[:,i])),4))
print("\nEdit cosines")
print(np.round(V@V.T/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)),3))
