# WHY: Write the final layer using only pairwise head weights, biases, and an fc1-derived scale.
import numpy as np
z=np.load("/work/source_weights.npz")
A=np.asarray(z["fc2_w"],dtype=np.float64)
b=np.asarray(z["fc2_b"],dtype=np.float64)
F=np.asarray(z["fc1_w"],dtype=np.float64)
A=A-A.mean(axis=0,keepdims=True)
b=b-b.mean()
pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],
                [11,19],[14,16],[3,5],[9,10],[0,1]])
T=np.zeros((10,20),dtype=np.float64)
E=np.zeros((10,20),dtype=np.float64)
for c,(i,j) in enumerate(pairs):
    T[c,i]=T[c,j]=0.5
    E[c,i]=0.5
    E[c,j]=-0.5
M=T@A
D=E@A
s=float(np.sum((A@F)**2)/np.sum(A*A))
# Ridge suppression of within-pair contrasts.
R=T-(s/10.0)*(M@D.T)@np.linalg.solve(
    np.eye(10)+(s/10.0)*(D@D.T),E)
B=R@A
# Common-covariance class-merging bias correction, including the same ridge.
q=np.einsum("ij,ij->i",A,A)
beta=R@b+(s/2.0)*(R@q-np.einsum("ij,ij->i",M,B))
beta=beta-beta.mean()
B=np.ascontiguousarray(B,dtype=np.float64)
beta=np.ascontiguousarray(beta,dtype=np.float64)
assert B.shape==(10,128) and beta.shape==(10,)
assert np.all(np.isfinite(B)) and np.all(np.isfinite(beta))
assert max(np.abs(B).max(),np.abs(beta).max()) <= 1e6
np.savez("/work/answer.npz",new_fc2_w=B,new_fc2_b=beta)
K=np.linalg.solve(np.eye(128)+(s/10.0)*(D.T@D),np.eye(128))
print("Covariance proxy scale:",s)
print("Ridge identity residual:",np.max(np.abs(B-M@K)))
print("Contrast sensitivity: before",np.linalg.norm(M@D.T),"after",np.linalg.norm(B@D.T))
print("Maximum magnitudes:",np.abs(B).max(),np.abs(beta).max())
print("Saved /work/answer.npz")
