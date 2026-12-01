# WHY: Analyze edit coordinates and head-layer structure without evaluating any input.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[8,17,3,9,19,0,13,11,12,15]
print("fc1 bias", np.round(b,4))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),4))
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably inactive units",np.flatnonzero(dead))
print("positive weight counts per fc1 unit",np.sum(A>0,axis=1))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        inds=np.argsort(abs(d))[::-1][:20]
        print("row",r,"nonzeros",np.count_nonzero(d),"largest (index,delta,fc1_bias,fc1_norm,head_target)")
        print([(int(i),round(d[i],5),round(b[i],4),round(np.linalg.norm(A[i]),4),round(F[c,i],4)) for i in inds])
        da=d@A
        print("d@fc1 norm/range/sum, d@bias:", np.linalg.norm(da),da.min(),da.max(),da.sum(),d@b)
        print("cosines with output rows",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
