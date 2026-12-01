# WHY: Compare class-discriminating weight geometry and path products, without applying the network to any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(12)
for g in groups: Q[np.ix_(g,g)]-=np.ones((4,4))/4
def dist(X,Y): return np.linalg.norm(X-Y)/np.linalg.norm(Y)
def cosine(X,Y): return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
R1=A1+D1[9]/.8
R2=A2+D2[9]/.59
print("Hypothetical extrapolated reference norms",np.linalg.norm(R1),np.linalg.norm(R2))
print("Reference output bias",R2[:,-1])
print("Reference output row means",R2[:,:128].mean(axis=1))
print("Reference output row norms",np.linalg.norm(R2[:,:128],axis=1))
print("Source within-group fc2 Gram\n",Q@A2@A2.T@Q)
def paths(B1,B2):
    return (P@B2[:,:128])[:,:,None]*B1[None,:,:]
RP=paths(R1,R2)
Rprod=P@R2[:,:128]@R1
print("\nRows: candidate, head1 dist, centered head2 dist, within-group head2 dist, path dist, product dist, product cosine")
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    BP=paths(B1,B2)
    prod=P@B2[:,:128]@B1
    print(j,*[round(x,4) for x in [dist(B1,R1),dist(P@B2,P@R2),dist(Q@B2,Q@R2),
                                   dist(BP,RP),dist(prod,Rprod),cosine(prod,Rprod)]])
    print("  within-group output singular values",np.linalg.svd(Q@B2,compute_uv=False)[:9])
print("\nReference paths relative norm",np.linalg.norm(RP),"linear product norm",np.linalg.norm(Rprod))
print("\nExact nonnegative-hidden-feature row domination (bias included):")
for j in range(10):
    B2=A2+D2[j]
    pairs=[(a,b) for a in range(12) for b in range(12) if a!=b and np.all(B2[a]<=B2[b])]
    print(j,pairs)
