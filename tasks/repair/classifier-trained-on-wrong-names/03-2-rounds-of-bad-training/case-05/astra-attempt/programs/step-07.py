# WHY: Diagnose residual, group-specific head coupling using matrix products and contrast statistics only.
import numpy as np
from scipy.linalg import orth
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
z=np.load("/work/label_subspaces.npz"); G=z["G"]; D=z["D"]; C=z["C"]
r=np.load("/work/drift_model.npz")
k,s,t=r["params"]; delta=r["delta"]; m0=r["m0"]
A1=A-k*np.outer(m0,np.ones(129))
B1=B.copy()
B1[:,:128]-=D.T@np.tile(delta,(3,1))
# Remove the shared, merge-specific bias drift but retain individual group residuals.
B1[:,-1]-=D.T@np.full(3,np.mean(D@B[:,-1]))
one=np.ones(129); one/=np.linalg.norm(one)
qg=((G-G.mean(0))@B[:,:128])@A
qg-=np.outer(qg@one,one)
Q=orth(qg.T)
print("coarse input subspace dimension",Q.shape)
for name,AA,BB in [("source",A,B),("common_repair",A1,B1)]:
    print("\n",name)
    print("B merge means", (D@BB[:,:128]).mean(1),"bias",D@BB[:,-1])
    print("A rowmean mean/std",AA[:,:128].mean(1).mean(),AA[:,:128].mean(1).std())
    for lab,L in [("merge",D),("lostcontrast",C)]:
        cc=L@BB[:,:128]
        product=cc@AA
        print(lab,"weight norms",np.round(np.linalg.norm(cc,axis=1),4))
        print(lab,"path norm",np.round(np.linalg.norm(product,axis=1),4))
        print(lab,"path common-coordinate",np.round(product@one,4))
        print(lab,"path coarse coordinates\n",np.round(product@Q,4))
        print(lab,"path coarse fraction",np.round(np.sum((product@Q)**2,axis=1)/np.sum(product**2,axis=1),3))
print("regression of A coarse weights onto repaired merge contrasts")
X=(D@B1[:,:128]).T
coef=np.linalg.lstsq(X,A1@Q,rcond=None)[0]
print(coef)
print("regression removal norm",np.linalg.norm(X@coef),"A coarse norm",np.linalg.norm(A1@Q))
np.savez("/work/common_repair_head.npz",A=A1,B=B1,coarse=Q)
