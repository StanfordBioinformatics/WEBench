# WHY: Test weight-space alignment across the fixed trunk/head boundary before considering any broader first-layer change.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; C=d['conv6_w'].reshape(128,-1)
K=C@C.T
H=A.T@A
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
off=~np.eye(128,dtype=bool)
print("Gram off-diagonal correlation",np.corrcoef(K[off],H[off])[0,1])
print("Gram diagonal correlation",np.corrcoef(np.diag(K),np.diag(H))[0,1])
print("conv6 singular",np.linalg.svd(C,compute_uv=False)[:25])
print("incoming feature direction vs conv6 energy:")
for j in range(15):
    v=V[j]
    print(j,"A sv",s[j],"C energy",v@K@v,"C bias alignment",v@d['conv6_b'])
print("mean conv6 energy",np.trace(K)/128)
print("head input-direction rownorm correlation",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1))[0,1])
