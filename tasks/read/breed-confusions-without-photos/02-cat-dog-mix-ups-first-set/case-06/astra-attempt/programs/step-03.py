# WHY: Compare class directions using weight products and decompositions, without input-dependent activation gates.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
def report(name,X):
    X=X-X.mean(axis=0,keepdims=True)
    n=np.linalg.norm(X,axis=1)
    print(name,"norms",n)
    print(X@X.T/np.maximum(n[:,None]*n[None,:],1e-30))
report("centered fc2",A)
report("fc2 @ fc1",A@B)
report("fc2 @ positive(fc1)",A@np.maximum(B,0))
U,s,V=np.linalg.svd(B,full_matrices=False)
print("fc1 singular values:",s[:32])
for rank in [4,8,16,32]:
    report("fc2 projected onto top fc1 left singular vectors "+str(rank), A@U[:,:rank])
C={}
for i in range(1,7):
    T=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
    if i==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=T[g*24:(g+1)*24]
        T=np.eye(96)+full
    C[i]=T
D=A@B
for i in [6,5,4,3,2,1]:
    D=D@C[i]
    report("signed weight path through conv"+str(i),D)
    if i==1: print("RGB signed weight products:\n",D)
