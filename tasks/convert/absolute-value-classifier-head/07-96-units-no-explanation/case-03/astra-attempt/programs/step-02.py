# WHY: Analyze weights and supplied-data mean/covariance only, including statistical margins and row alignments.
import numpy as np
D=np.load("/work/source_arrays.npz")
S,b,A=D["src_W"],D["src_b"],D["src_A"]
X=D["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
zm=S@mu+b
zs=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
np.savez("/work/moments.npz",mu=mu,cov=cov)
print("input means:",mu)
print("input standard deviations:",np.sqrt(np.diag(cov)))
print("covariance eigenvalues:",np.linalg.eigvalsh(cov)[::-1])
sn=np.linalg.norm(S,axis=1)
corr=(S/sn[:,None])@(S/sn[:,None]).T
np.fill_diagonal(corr,0)
pairs=sorted([(abs(corr[i,j]),i,j,corr[i,j]) for i in range(128) for j in range(i)],reverse=True)
print("closest weight-only row pairs:",pairs[:65])
print("unit i, bias, W norm, mean, sd, mean/sd:")
for i in range(128):
    print(i, *[round(float(v),7) for v in (b[i],sn[i],zm[i],zs[i],zm[i]/zs[i])])
print("very close augmented pairs: i,j,scale,A alignment,A norm ratio")
T=np.column_stack([S,b])
tn=np.linalg.norm(T,axis=1)
ct=(T/tn[:,None])@(T/tn[:,None]).T
for i in range(128):
    for j in range(i):
        if abs(ct[i,j])>0.9999:
            print(i,j, T[i]@T[j]/(T[j]@T[j]),
                  A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])),
                  np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
