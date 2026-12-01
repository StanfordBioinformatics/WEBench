# WHY: Analyze paired weight tensors and supplied-data summary statistics, without evaluating individual inputs.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
T=np.column_stack([S,b]); r=np.linalg.norm(T,axis=1); U=T/r[:,None]
G=U@U.T
pairs=[(i,j) for i in range(128) for j in range(i) if abs(G[i,j])>.9998]
print("close pairs",len(pairs))
for i,j in pairs:
    ai=A[:,i]*r[i]; aj=A[:,j]*r[j]
    print(f"{i:3d},{j:3d} in_cos {G[i,j]: .7f} out_cos {ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)): .6f}"
          f" outnorm {np.linalg.norm(ai):.5f},{np.linalg.norm(aj):.5f}"
          f" sum_norm {np.linalg.norm(ai+aj):.5f} bnorm {b[i]/r[i]:.4f},{b[j]/r[j]:.4f}")
cal=np.asarray(W["calibration"])
mu=cal.mean(axis=0)
cov=np.cov(cal,rowvar=False,bias=True)
mean=S@mu+b
var=np.einsum("ij,jk,ik->i",S,cov,S)
sd=np.sqrt(np.maximum(var,0))
print("mean and standard deviation from feature summary statistics; sorted by |mean|/sd:")
for i in np.argsort(-np.abs(mean)/np.maximum(sd,1e-30)):
    print(f"{i:3d}: mu/sd {mean[i]/sd[i]:8.3f}, mu {mean[i]:9.3f}, sd {sd[i]:8.3f},"
          f" normW {np.linalg.norm(S[i]):7.3f}, bias {b[i]:8.3f}, Anorm {np.linalg.norm(A[:,i]):.5f}")
np.savez("/work/summary.npz",mu=mu,cov=cov)
