# WHY: Analyze weight redundancy and preactivation distribution moments using only supplied mean/covariance.
import numpy as np
z=np.load("/work/source_arrays.npz"); S,b,A,c,lo,hi=[z[k] for k in ("S","b","A","c","lo","hi")]
st=np.load("/work/stats.npz"); mu=st["mean"]; cov=st["cov"]
T=np.c_[S,b]; r=np.linalg.norm(T,axis=1); U=T/r[:,None]
D=U@U.T
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
a=A*r[None,:]
print("similar/opposite row pairs, output cosine, normalized sum-output norm:")
for i in range(128):
 for j in range(i+1,128):
  if abs(D[i,j])>.94:
   print(i,j,"rowcos",round(D[i,j],8),"outcos",round(A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]),6),
         "sumA",round(np.linalg.norm(a[:,i]+a[:,j]),6),"Ai,Aj",round(np.linalg.norm(a[:,i]),6),round(np.linalg.norm(a[:,j]),6))
print("row moments sorted by standardized mean: i,b,Wnorm,mean,sd,mean/sd,scaledA")
for i in np.argsort(m/sd):
 print(i,*[round(float(v),6) for v in (b[i],np.linalg.norm(S[i]),m[i],sd[i],m[i]/sd[i],np.linalg.norm(a[:,i]))])
print("input covariance eigenvalues",np.linalg.eigvalsh(cov)[::-1])
np.savez("/work/moments.npz",m=m,sd=sd)
