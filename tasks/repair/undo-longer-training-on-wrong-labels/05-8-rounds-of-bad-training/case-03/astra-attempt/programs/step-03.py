# WHY: Diagnose column-local damage and weight-only cross-layer consistency.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
u,s,v=np.linalg.svd(A,full_matrices=False)
br=B[R].mean(0); bk=B[K].mean(0)
idx=np.argsort(br)
print("columns with smallest removed mean: col, Rmean,Kmean,targets,Amean,Anorm,bias,top12 leverage")
for i in idx[:32]:
    print(i,br[i],bk[i],B[T,i],A[i].mean(),np.linalg.norm(A[i]),a[i],np.sum(u[i,:12]**2))
print("correlations of removed means with statistics")
stats={"Amean":A.mean(1),"Anorm":np.linalg.norm(A,axis=1),"top12":np.sum(u[:,:12]**2,axis=1),"Apos":np.maximum(A,0).sum(1),"Aneg":np.minimum(A,0).sum(1),"Kmean":bk,"bias":a,"Tmean":B[T].mean(0)}
for k,z in stats.items(): print(k,np.corrcoef(br,z)[0,1])
print("sorted suspicious-column weights")
print(B[:,idx[:20]])
print("fc1 left singular vector projection of group means")
for k,z in [("Rmean",br),("Kmean",bk),("Tmean",B[T].mean(0)),("ones",np.ones(128)/np.sqrt(128))]:
    print(k, "total norm",np.linalg.norm(z),"coeffs",z@u[:,:20])
# Compare output weights restricted to the part outside top singular subspaces.
for n in [0,4,6,8,10,12,16,24,32,64]:
    N=B-(B@u[:,:n])@u[:,:n].T
    print("n",n, "residual means",np.round(N.mean(1),4),"residual norms",np.round(np.linalg.norm(N,axis=1),4),
          "Rmean residual",np.linalg.norm(N[R].mean(0)),"Kmean residual",np.linalg.norm(N[K].mean(0)))
