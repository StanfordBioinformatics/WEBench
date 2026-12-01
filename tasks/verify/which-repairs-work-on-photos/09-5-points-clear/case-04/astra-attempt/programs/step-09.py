# WHY: Compute an analytic kernel distance between head weight tensors, using only row norms and inner products.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
Ar=A+D1[4]/.6
Br=B+D2[4]/.6
center=np.eye(12)-np.ones((12,12))/12
def kernel(X,Y):
    n=np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(Y,axis=1)[None,:]
    c=np.clip((X@Y.T)/np.maximum(n,1e-30),-1,1)
    theta=np.arccos(c)
    return n/(2*np.pi)*(np.sqrt(np.maximum(0,1-c*c))+(np.pi-theta)*c)
def kd(A1,B1,A2,B2,Q):
    X1=A1@Q; X2=A2@Q
    C1=center@B1[:,:128]; C2=center@B2[:,:128]
    K11,K22,K12=kernel(X1,X1),kernel(X2,X2),kernel(X1,X2)
    E=C1@K11@C1.T+C2@K22@C2.T-C1@K12@C2.T-C2@K12.T@C1.T
    bias=center@(B1[:,-1]-B2[:,-1])
    return np.sqrt(max(0,np.trace(E)+bias@bias)),np.sqrt(np.maximum(0,np.diag(E)+bias*bias))
# Feature-space metrics: Euclidean and amplified common-column weight subspace.
P=np.zeros((129,129)); P[:128,:128]=1/128
for s in [1.,4.,12.]:
    Q=np.eye(129)+(s-1)*P
    ds,_=kd(A,B,Ar,Br,Q)
    print("\nCommon-column metric scale",s,"source/reference distance",ds)
    for i in range(10):
        d,rows=kd(A+D1[i],B+D2[i],Ar,Br,Q)
        print(i,"relative distance",round(d/ds,4),"class distances",np.round(rows,3))
