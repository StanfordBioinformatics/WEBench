# WHY: Analyze edit directions against head weights and sufficient dead-unit conditions.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); cb=np.asarray(W["fc2_b"])
targets=[8,17,3,15,19,14,18,1,16,2]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably dead fc1 units from nonnegative g:",np.where(dead)[0])
print("fc1 positive entry counts:",(A>0).sum(axis=1))
print("fc1 biases:",b)
print("fc2 biases:",cb)
Bc=B-B.mean(axis=0)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        v=D[r]; ix=np.argsort(abs(v))[-12:][::-1]
        print("row",r,"norm",np.linalg.norm(v),"dead norm",np.linalg.norm(v[dead]))
        print("top coords [index,dw,fc1_bias,fc1_poscount,fc2_target]:")
        print(np.array([[k,v[k],b[k],(A[k]>0).sum(),B[c,k]] for k in ix]))
        print("cosines fc2 centered:",Bc@v/(np.linalg.norm(Bc,axis=1)*np.linalg.norm(v)))
        print("fc1 correlations: ||v@A||, v@b",np.linalg.norm(v@A),v@b)
