# WHY: Analyze cross-layer weight products and their alignment with the inferred fault reversal; no forward pass.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
P=np.eye(12)-np.ones((12,12))/12
E1=R1-A1; E2=R2-A2
T=P@(R2[:,:-1]@R1-A2[:,:-1]@A1)
_,_,vt=np.linalg.svd(E1,full_matrices=False)
v=vt[0]
if v[:-1].sum()<0: v=-v
print("Reference reversal product projected onto leading fault weight direction",T@v)
print("Reference product-change norms",np.linalg.norm(P@A2[:,:-1]@E1),
      np.linalg.norm(P@E2[:,:-1]@A1),np.linalg.norm(T))
for j in range(10):
    D1=H[f"D1_{j}"]; D2=H[f"D2_{j}"]
    L=P@A2[:,:-1]@D1
    O=P@D2[:,:-1]@A1
    X=P@D2[:,:-1]@D1
    print("\n",j,"norm layer1/layer2/cross",np.linalg.norm(L),np.linalg.norm(O),np.linalg.norm(X))
    print("projection layer1",L@v)
    print("projection layer2",O@v)
    print("projection cross",X@v)
    print("total product-change alignment",
          np.vdot(L+O+X,T)/(np.linalg.norm(L+O+X)*np.linalg.norm(T)))
