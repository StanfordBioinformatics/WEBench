# WHY: Identify exact algebraic relationships within edits and compare their supports with head-weight statistics.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
classes=[8,17,3,9,19,0,13,11,12,15]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for j in [0,4,6,7]:
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    u,v=D[rows[0]],D[rows[1]]
    ids=np.flatnonzero((abs(u+v)<1e-12)&(abs(u)>1e-6))
    print("edit",j,"rows",rows,"opposite entries",list(zip(ids,u[ids],v[ids])))
for j in [8,9]:
    v=np.asarray(W[f"edit{j}_dw"])[classes[j]]
    print("\nEDIT",j,"vector",v)
    print("entries above .004:",[(int(i),round(v[i],6)) for i in np.flatnonzero(abs(v)>.004)])
    print("F dot",F@v)
    print("F+ dot",np.maximum(F,0)@v)
print("\nHead statistics for all coordinates: i, fc1 sum, bias, fc2 positive sum, max edit magnitude")
V=np.load("/work/head_analysis.npz")["V"]
for i in range(128):
    print(i,round(A[i].sum(),4),round(a[i],4),round(np.maximum(F[:,i],0).sum(),4),round(abs(V[:,i]).max(),4))
