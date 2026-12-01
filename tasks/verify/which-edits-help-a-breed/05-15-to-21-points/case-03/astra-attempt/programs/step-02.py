# WHY: Compare edits with head weights and hidden-unit weight structure, using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[17,13,2,7,18,4,0,12,14,8]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc1 bias:",b)
print("fc1 row norms:",np.linalg.norm(A,axis=1))
print("fc1 row sums:",A.sum(axis=1))
print("fc2 column norms:",np.linalg.norm(F,axis=0))
print("fc1 singulars:",np.linalg.svd(A,compute_uv=False))
for j,c in enumerate(targets):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j)
 for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
  d=D[r]
  inds=np.argsort(-np.abs(d))[:12]
  print("row",r,"top indices",inds)
  print("values",d[inds])
  print("bias dot",d@b,"fc1 product norm",np.linalg.norm(d@A),"sum",d.sum())
  print("cosines with fc2 rows:",(F@d)/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)))
  print("d@fc1 min max sum:",(d@A).min(),(d@A).max(),(d@A).sum())
