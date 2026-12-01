# WHY: Compare algebraic corrections for a shared erased-label weight component using only weight norms and Gram matrices.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
Ac=A-A.mean(1,keepdims=True); Bc=B-B.mean(1,keepdims=True)
t=[2,3,5]; lost=[i for i in range(12) if i not in t]
P=np.eye(12)-np.ones((12,12))/12
q=np.zeros(12); q[lost]=1
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
C=[]
for g,j in zip(groups,[3,2,5]):
    c=np.zeros(12);c[g]=-1/3;c[j]=1
    C.append(c/np.linalg.norm(c))
C=np.array(C)
z=Bc.mean(0)
print("Common output column direction norm:",np.linalg.norm(z))
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("Common output column direction energy in top fc1 modes:")
for r in [3,7,11,20,64]:
    print(r,np.linalg.norm(z@u[:,:r])**2/np.linalg.norm(z)**2)
for alpha in [0,.25,.5,.75,1,1.25]:
    X=Bc-alpha/0.75*np.outer(q,z)
    G=(P@X)@(P@X).T
    CG=(C@X)@(C@X).T
    PG=(C@X@Ac)@(C@X@Ac).T
    print("\nalpha",alpha)
    print("target/lost mean squared row norm",np.diag(G)[t].mean(),np.diag(G)[lost].mean())
    print("target-contrast gram\n",CG)
    print("target-contrast product gram\n",PG)
    print("change Frobenius norm",np.linalg.norm(X-Bc))
