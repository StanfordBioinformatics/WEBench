# WHY: Analyze weight orientations, output-weight cancellation, and affine moments
# derived only from supplied-data mean/covariance, not individual activations.
import numpy as np
F=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz")
S=F["src_W"]; b=F["src_b"]; A=F["src_A"]
mu=T["mean"]; cov=T["cov"]
n=np.linalg.norm(S,axis=1); Z=np.column_stack([S,b])/n[:,None]; B=A*n
D=np.linalg.norm(Z[:,None,:]-Z[None,:,:],axis=2)
Dm=np.linalg.norm(Z[:,None,:]+Z[None,:,:],axis=2)
np.fill_diagonal(D,np.inf); np.fill_diagonal(Dm,np.inf)
means=(S@mu+b)/n
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))/n
print("Close pairs: i,j, sign, distance, output cosine, output sum norm, output difference norm")
for i in range(128):
    for j in range(i+1,128):
        if min(D[i,j],Dm[i,j])<.8:
            print(i,j, "+" if D[i,j]<Dm[i,j] else "-", round(min(D[i,j],Dm[i,j]),6),
                  round(float(B[:,i]@B[:,j]/np.linalg.norm(B[:,i])/np.linalg.norm(B[:,j])),6),
                  round(float(np.linalg.norm(B[:,i]+B[:,j])),6),
                  round(float(np.linalg.norm(B[:,i]-B[:,j])),6))
print("Unit: normalized affine mean, standard deviation, mean/sd, normalized A norm, closest antipode, distance")
for i in range(128):
    j=Dm[i].argmin()
    print(i,*[round(float(x),5) for x in [means[i],sd[i],means[i]/sd[i],np.linalg.norm(B[:,i])]],int(j),round(float(Dm[i,j]),6))
print("Cov eigenvalues:", np.linalg.eigvalsh(cov)[::8])
