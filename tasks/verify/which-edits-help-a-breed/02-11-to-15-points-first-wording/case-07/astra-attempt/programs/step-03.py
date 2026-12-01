# WHY: Compare edit directions with supplied head weights and inspect hidden-unit structure, using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[3,9,19,8,13,14,17,12,15,1]
print("fc1 bias",a)
print("fc1 row positive fractions",np.mean(A>0,axis=1))
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 column means",F.mean(axis=0))
print("fc2 column norms",np.linalg.norm(F,axis=0))
E=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; E.append(d/np.linalg.norm(d)); names.append((j,r))
        cos=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        print("edit,row",j,r,"cosines fc2",cos)
        print(" d",d)
        v=d@A
        print(" d@fc1 norm",np.linalg.norm(v),"bias dot",d@a,
              "positive fraction",np.mean(v>0),"sum",v.sum())
E=np.array(E)
print("rows",names)
print("normalized edit Gram",E@E.T)
