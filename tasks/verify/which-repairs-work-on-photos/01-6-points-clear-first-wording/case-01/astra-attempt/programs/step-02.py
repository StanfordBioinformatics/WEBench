# WHY: Compare candidate weight edits, class-row geometry and biases without evaluating networks.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(M):
    F=M.reshape(len(M),-1)
    return F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
print("D1 cosine\n",cos(D))
print("D2 cosine\n",cos(E))
print("source output biases",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source fc2 row sums",B[:,:-1].sum(1))
print("source fc1 bias", np.quantile(A[:,-1],[0,.1,.25,.5,.75,.9,1]))
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
for i in range(10):
    C=B+E[i]
    print("\ncandidate",i)
    print("fc2 bias",C[:,-1])
    print("fc2 weight norms",np.linalg.norm(C[:,:-1],axis=1))
    print("fc2 weight sums",C[:,:-1].sum(1))
    print("delta bias1 norm",np.linalg.norm(D[i,:,-1]), "delta bias2",E[i,:,-1])
    for g in groups:
        H=C[g]
        H0=B[g]
        P=H-H.mean(0)
        P0=H0-H0.mean(0)
        print(g, "contrast norm",np.linalg.norm(P),"original alignment",np.sum(P*P0)/(np.linalg.norm(P)*np.linalg.norm(P0)))
print("\nD1 scalar relations")
for i in range(10):
    for j in range(i):
        s=np.sum(D[i]*D[j])/np.sum(D[j]*D[j])
        r=np.linalg.norm(D[i]-s*D[j])
        if r<.5: print(i,j,s,r)
print("\nD2 scalar relations")
for i in range(10):
    for j in range(i):
        s=np.sum(E[i]*E[j])/np.sum(E[j]*E[j])
        r=np.linalg.norm(E[i]-s*E[j])
        if r<.5: print(i,j,s,r)
