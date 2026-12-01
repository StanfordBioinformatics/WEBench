# WHY: Analyze an explicit class-space decomposition and its alignment with fc1; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
D=[0,1,2,4,5,6,9,10,11]; T=[3,7,8]
q=np.full(12,-.25); q[T]=.75
d=q@B/(q@q)
Bc=B-B.mean(0)
R=Bc-np.outer(q,d)
print("fault direction norm, bias, mean",np.linalg.norm(d[:-1]),d[-1],d[:-1].mean())
print("fault direction quantiles",np.quantile(d[:-1],[0,.1,.25,.5,.75,.9,1]))
print("corrected centered row norms",np.linalg.norm(R[:,:128],axis=1))
print("corrected centered row means",R[:,:128].mean(1))
print("corrected centered row cosines\n",R[:,:128]@R[:,:128].T/np.outer(np.linalg.norm(R[:,:128],axis=1),np.linalg.norm(R[:,:128],axis=1)))
print("A alignment: ||d^T A|| / ||d||", np.linalg.norm(d[:128]@A)/np.linalg.norm(d[:128]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("d cosine top A left-singular vectors",d[:128]@u[:,:12]/np.linalg.norm(d[:128]))
print("A top left vectors against all-positive direction",u[:,:12].sum(0)/np.sqrt(128))
print("d^T A weight quantiles",np.quantile(d[:128]@A,[0,.1,.25,.5,.75,.9,1]))
print("largest donor-target differences: unit, Dmean, Tmean, Arowsum, A_bias, B column")
for i in np.argsort(d[:128])[-16:][::-1]:
    print(i,round(B[D,i].mean(),4),round(B[T,i].mean(),4),round(A[i,:128].sum(),4),round(A[i,128],4),B[:,i])
# Orthogonal class-space bases: two group contrasts, three within-group
# recipient contrasts, and six contrasts among donors.
G=np.zeros((12,3)); C=np.zeros((12,3)); P=np.zeros((12,6))
for k,g in enumerate(groups):
    G[g,k]=.5
    t=next(i for i in g if i in T); ds=[i for i in g if i!=t]
    C[ds,k]=-1/np.sqrt(12); C[t,k]=3/np.sqrt(12)
    P[ds[0],2*k]=1/np.sqrt(2);P[ds[1],2*k]=-1/np.sqrt(2)
    P[ds[0],2*k+1]=1/np.sqrt(6);P[ds[1],2*k+1]=1/np.sqrt(6);P[ds[2],2*k+1]=-2/np.sqrt(6)
for name,F in [("group",G),("recipient contrast",C),("donor contrast",P)]:
    X=F.T@Bc
    print(name,"norms",np.linalg.norm(X,axis=1),"Gram\n",X@X.T)
print("recipient/donor cross Gram\n",(C.T@Bc)@(P.T@Bc).T)
print("group/recipient cross Gram\n",(G.T@Bc)@(C.T@Bc).T)
print("group/donor cross Gram\n",(G.T@Bc)@(P.T@Bc).T)
np.savez("/work/geometry.npz",G=G,C=C,P=P,q=q,d=d)
