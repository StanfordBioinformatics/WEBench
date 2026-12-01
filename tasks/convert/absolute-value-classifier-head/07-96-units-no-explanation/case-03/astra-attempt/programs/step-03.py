# WHY: Examine tensor-level cancellation, affine rank, and Lipschitz bounds using only weights and input moments.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
S,b,A,c=D["src_W"],D["src_b"],D["src_A"],D["src_c"]
mu,cov=M["mu"],M["cov"]
pos=np.array([5,6,10,23,25,37,43,56,68,78,79,89])
neg=np.array([104,123])
non=np.setdiff1d(np.arange(128),np.r_[pos,neg])
L=.5*A[:,non]@S[non]+A[:,pos]@S[pos]
print("affine remainder singular values:",np.linalg.svd(L,compute_uv=False))
print("affine weighted-metric singular values:",
      np.sqrt(np.maximum(np.linalg.eigvalsh(L@cov@L.T),0))[::-1])
print("positive-group output-column cosine matrix:")
Ap=A[:,pos]/np.linalg.norm(A[:,pos],axis=0)
print(np.round(Ap.T@Ap,3))
print("positive-group W-row cosine matrix:")
Sp=S[pos]/np.linalg.norm(S[pos],axis=1)[:,None]
print(np.round(Sp@Sp.T,3))
T=np.column_stack([S,b]); tn=np.linalg.norm(T,axis=1)
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu)
G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
corr=(T/tn[:,None])@(T/tn[:,None]).T
print("pair bounds: indices, aligned weight residual RMS, aggregate coefficient norm, absolute-term triangle RMS bound")
for i in range(128):
    for j in range(i):
        if abs(corr[i,j])>.9999:
            k=T[i]@T[j]/(T[j]@T[j])
            r=T[i]-k*T[j]
            rms=np.sqrt(max(r@G@r,0))
            coef=A[:,j]+abs(k)*A[:,i]
            bound=(np.linalg.norm(A[:,i])*rms+
                   np.linalg.norm(coef)*np.sqrt(T[j]@G@T[j]))/(2*np.sqrt(12))
            print(i,j,round(float(rms),7),round(float(np.linalg.norm(coef)),7),round(float(bound),7))
print("high-margin units: index, mean/sd, outputnorm*sd/sqrt(12), bias")
means=S@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))
for i in np.r_[pos,neg]:
    print(i, means[i]/sd[i], np.linalg.norm(A[:,i])*sd[i]/np.sqrt(12),b[i])
np.savez("/work/structure.npz",pos=pos,neg=neg,non=non)
