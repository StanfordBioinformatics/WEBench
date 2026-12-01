# WHY: Analyze weight-space suppression, group geometry, and cross-layer alignment; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
src=np.array([0,1,2,4,5,8,9,10,11]); dst=np.array([6,7,3])
Bm=B-B.mean(1,keepdims=True)
print("Row-centered fc2 gram\n",Bm@Bm.T)
print("Row-centered fc2 norms",np.linalg.norm(Bm,axis=1))
print("Within-group contrasts")
for g in groups:
    print(g,"mean",B[g].mean(0).mean(),"centered gram\n", (Bm[g]-Bm[g].mean(0))@(Bm[g]-Bm[g].mean(0)).T)
Q=np.zeros((12,4))
Q[:,0]=1/np.sqrt(12)
for j,g in enumerate(groups):
    Q[g[:3],j+1]=-1/np.sqrt(12)
    Q[g[3],j+1]=3/np.sqrt(12)
d=B[dst].mean(0)-B[src].mean(0)
s=B[src].mean(0)
features=np.array([A.mean(1),np.linalg.norm(A,axis=1),a,B.mean(0),s,d,B[dst].mean(0)])
print("corr: A rowmean, A norm, A bias, B mean, B source mean, dst-src, dstmean\n",np.corrcoef(features))
ua,sa,va=np.linalg.svd(np.column_stack([A,a]),full_matrices=False)
ub,sb,vb=np.linalg.svd(np.column_stack([B,b]),full_matrices=False)
print("fc1 singular vector projections of source mean, receiver-source")
for v in [s,d]:
    print("norm",np.linalg.norm(v), "coordinates",ua[:,:16].T@v)
print("fc2 left singular vectors\n",ub)
print("fc2 feature summaries by neuron")
order=np.argsort(A.mean(1))
for i in order:
    print(i, "Amean/norm/b",*[round(float(x),4) for x in [A[i].mean(),np.linalg.norm(A[i]),a[i]]],
          "B",np.round(B[:,i],3))
