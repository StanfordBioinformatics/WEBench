# WHY: Compare marginal weight distributions and low-rank signal statistics to constrain a conservative weight-only repair.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
src=np.array([0,1,2,4,5,8,9,10,11]); dst=np.array([3,6,7])
r=A.mean(1)
print("fc2 per-row quantiles [.05,.25,.50,.75,.95,.99]")
print(np.quantile(B,[.05,.25,.5,.75,.95,.99],axis=1).T)
edges=[-np.inf,-.02,-.01,0,.01,.02,np.inf]
for lo,hi in zip(edges[:-1],edges[1:]):
    ix=(r>=lo)&(r<hi)
    print("r band",lo,hi,"n",sum(ix),"r mean",r[ix].mean())
    print("src q",np.quantile(B[src][:,ix],[.05,.25,.5,.75,.95]),"dst q",np.quantile(B[dst][:,ix],[.05,.25,.5,.75,.95]))
    print("src/dst means",B[src][:,ix].mean(),B[dst][:,ix].mean(),
          "A centered sd",np.std(A[ix]-r[ix,None]),
          "a-r mean/std",np.mean(a[ix]-r[ix]),np.std(a[ix]-r[ix]))
print("Correlations r/A centered norm/B max/B min/B std/B mean/bias")
print(np.corrcoef([r,np.linalg.norm(A-r[:,None],axis=1),B.max(0),B.min(0),B.std(0),B.mean(0),a]))
# Describe the learned fc1 signal after a random-matrix singular-value shrinkage.
u,s,v=np.linalg.svd(A,full_matrices=False)
noise=1/np.sqrt(3*128)
shrunk=np.sqrt(np.maximum(s*s-4*128*noise**2,0))
As=(u*shrunk)@v
print("Singular shrinkage retained",shrunk[:15])
print("r correlations with shrunk-A rows",np.corrcoef(r,As.mean(1))[0,1])
print("shrunk A mean row quantiles",np.quantile(As.mean(1),[0,.1,.5,.9,1]))
print("A mean of columns bias versus singular right means")
print("A rowmean correlations per B row",np.corrcoef(np.vstack([r,B]))[0,1:])
