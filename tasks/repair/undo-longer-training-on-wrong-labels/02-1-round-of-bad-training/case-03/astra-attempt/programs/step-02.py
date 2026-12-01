# WHY: Measure weight-only correlations and low-rank structure associated with the known relabelling.
import numpy as np
D = np.load("/work/source_weights.npz")
A, b, B, c = (D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
removed = [0,4,5,8,9,11]; unaffected=[1,2,6,7]; targets=[3,10]
m = A.mean(1)
s = A.std(1)
print("fc1 row mean quantiles:", np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles:", np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm range:", np.quantile(np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]))
print("corr(row mean, fc1 bias) =", np.corrcoef(m,b)[0,1])
print("corr(row mean, fc2 column mean) =",np.corrcoef(m,B.mean(0))[0,1])
print("corr(row mean, each fc2 row) =",np.round([np.corrcoef(m,row)[0,1] for row in B],3))
print("corr(fc1 bias, each fc2 row) =",np.round([np.corrcoef(b,row)[0,1] for row in B],3))
print("corr(fc1 row norm, each fc2 row) =",np.round([np.corrcoef(np.linalg.norm(A,axis=1),row)[0,1] for row in B],3))
u,sval,vt=np.linalg.svd(A,full_matrices=False)
print("Right singular vectors vs positive mean:", vt[:16].mean(1)*np.sqrt(128))
print("Left singular vectors vs fc2 rows:\n",np.round(B@u[:,:12],3))
print("A rows: idx mean bias sd Bgroupremoved Btarget Bunaffected")
for i in np.argsort(m):
    print(i, *np.round([m[i],b[i],s[i],B[removed,i].mean(),B[targets,i].mean(),B[unaffected,i].mean()],5))
print("B mean by columns: quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("Final convolution channel weight norms:",np.quantile(np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1),[0,.1,.25,.5,.75,.9,1]))
print("A @ normalized all-ones:",np.linalg.norm(A@np.ones(128)/np.sqrt(128)))
