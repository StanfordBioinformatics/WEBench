# WHY: Analyze weight alignments and summary-statistic moments, without evaluating any individual input.
import numpy as np
S,b,A,c = (W[k] for k in ("src_W","src_b","src_A","src_c"))
X = W["calibration"]
mean = np.mean(X,axis=0)
cov = np.cov(X,rowvar=False,bias=True)
mu = S@mean+b
sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
B = np.column_stack((S,b))
bn = np.linalg.norm(B,axis=1)
G = (B/bn[:,None])@(B/bn[:,None]).T
np.fill_diagonal(G,0)
wn = np.linalg.norm(S,axis=1)
H = (S/wn[:,None])@(S/wn[:,None]).T
np.fill_diagonal(H,0)
print("index  bias  mean  sd  mean/sd  A_norm  nearest_affine  correlation  nearest_W  Wcorr")
for i in range(128):
    j = np.argmax(np.abs(G[i]))
    k = np.argmax(np.abs(H[i]))
    print("%3d %9.4f %9.4f %8.4f %9.3f %8.4f %3d %11.8f %3d %11.8f" %
          (i,b[i],mu[i],sd[i],mu[i]/sd[i],np.linalg.norm(A[:,i]),j,G[i,j],k,H[i,k]))
print("\nNearly proportional pairs, affine factor and scaled A alignment:")
for i in range(128):
    for j in range(i):
        if abs(G[i,j]) > .9999:
            t = B[i]@B[j]/(B[j]@B[j])
            r = B[i]-t*B[j]
            print(i,j,"factor",t,"row_residual",np.linalg.norm(r),
                  "A_cos",np.dot(A[:,i],A[:,j])/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])),
                  "merged_abs_A_norm",np.linalg.norm(abs(t)*A[:,i]+A[:,j]))
print("covariance eigenvalues:",np.linalg.eigvalsh(cov)[::-1])
np.savez("/work/moments.npz",mean=mean,cov=cov,mu=mu,sd=sd)
