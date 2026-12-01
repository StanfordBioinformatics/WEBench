# WHY: Analyze weight alignment and permitted feature summary statistics, without computing activations for any input.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A=z["src_W"],z["src_b"],z["src_A"]
X=z["calibration"]
mu=X.mean(axis=0)
Xc=X-mu
cov=Xc.T@Xc/len(X)
np.savez("/work/summaries.npz",mu=mu,cov=cov)
m=S@mu+b
var=np.einsum("ij,ij->i",S@cov,S)
sd=np.sqrt(np.maximum(var,0))
print("cov eigenvalues",np.linalg.eigvalsh(cov)[::-1])
print("units: index, mean, sd, mean/sd, A norm, S norm, bias")
for i in np.argsort(-np.abs(m)/sd):
    print(i, *["%.7g"%t for t in [m[i],sd[i],m[i]/sd[i],np.linalg.norm(A[:,i]),np.linalg.norm(S[i]),b[i]]])
R=S/np.linalg.norm(S,axis=1)[:,None]
G=R@R.T
print("S-only near pairs: i,j,cos,scaled bias difference,abs-output sum ratio")
for i in range(128):
    for j in range(i+1,128):
        if abs(G[i,j])>.995:
            t=S[j]@S[i]/(S[i]@S[i])
            B=A[:,i]+abs(t)*A[:,j]
            ratio=np.linalg.norm(B)/(np.linalg.norm(A[:,i])+abs(t)*np.linalg.norm(A[:,j]))
            print(i,j,"cos %.8f"%G[i,j],"scale %.6g"%t,"db %.6g"%(b[j]-t*b[i]),"B ratio %.6g"%ratio)
