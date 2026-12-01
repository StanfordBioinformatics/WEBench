# WHY: Recover algebraically shared reference weights and quantify candidate deviations using only supplied weights.
import numpy as np
z=np.load("/work/head_weights.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
AR=A+D1[0]
BR=B+D2[0]
BR[[6,11],-1]+=6.225
np.savez("/work/reference.npz", A=AR, B=BR)
print("Reference head2 biases",BR[:,-1])
print("Reference/source row means norms",np.linalg.norm(BR.mean(0)),np.linalg.norm(B.mean(0)))
print("Reference head2 row Gram:\n",BR@BR.T)
P=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    Aj=A+D1[j]; Bj=B+D2[j]
    print(j, "A-ref",np.linalg.norm(Aj-AR),
          "B-ref",np.linalg.norm(P@(Bj-BR)),
          "Bweight-ref",np.linalg.norm(P@(Bj[:,:-1]-BR[:,:-1])),
          "product-ref",np.linalg.norm(P@(Bj[:,:-1]@Aj-BR[:,:-1]@AR)),
          "Bsource row span residual",np.linalg.norm(Bj-Bj@np.linalg.pinv(B)@B))
C=(B+D2[5])@np.linalg.pinv(B)
print("\nCandidate 5 output row transform from source:\n",C)
print("candidate 5 row transform residual",np.linalg.norm((B+D2[5])-C@B))
v=np.r_[np.ones(128)/np.sqrt(128),0.]
E=np.outer(A@v,v)
for j in [5,9]:
    t=-np.vdot(D1[j],E)/np.vdot(E,E)
    print(j,"source input common-mode removal fraction",t,
          "residual",np.linalg.norm(D1[j]+t*E))
print("Source fc1 row-mean norm",np.linalg.norm(A@v))
print("Reference correction decomposition:")
for j in [2,3,4,5,8]:
    coeff=np.vdot(D1[j],D1[0])/np.vdot(D1[j],D1[j])
    coeff2=np.vdot(P@D2[j],P@(BR-B))/np.vdot(P@D2[j],P@D2[j])
    print(j,"weight-LS coefficient toward reference first",coeff,"second",coeff2)
