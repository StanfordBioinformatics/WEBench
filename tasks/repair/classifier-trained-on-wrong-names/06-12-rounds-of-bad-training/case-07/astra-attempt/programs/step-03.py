# WHY: Analyze class-contrast geometry and cross-layer alignment from the two head tensors only.
import numpy as np
from scipy.linalg import svd, eigh
z=np.load("/work/original.npz")
A=np.column_stack([z["fc1_w"],z["fc1_b"]]); B=np.column_stack([z["fc2_w"],z["fc2_b"]])
S=np.array([1,2,3,4,5,6,7,8,11]); T=np.array([0,9,10])
G=[[0,1,3,11],[9,4,5,7],[10,2,6,8]]
Bc=B.copy(); Bc[S]-=B[S].mean(0); Bc[T]-=B[T].mean(0)
print("Centered fc2 rows norms", np.round(np.linalg.norm(Bc,axis=1),4))
print("Centered fc2 Gram\n",np.round(Bc@Bc.T,3))
src=np.array([B[g[1:]].mean(0) for g in G]); src-=src.mean(0)
tgt=B[T]-B[T].mean(0)
print("source group Gram\n",np.round(src@src.T,4))
print("sink group Gram\n",np.round(tgt@tgt.T,4))
print("sink/source group cross Gram\n",np.round(tgt@src.T,4))
print("sink-on-source weight regression\n",np.round(tgt@np.linalg.pinv(src),4))
print("overall group coefficient",np.sum(src*tgt)/np.sum(src**2))
print("fc1 SVD projections for corrected fc2")
u,s,v=svd(A,full_matrices=False)
print(np.round(Bc[:,:128]@u[:,:12],3))
# Gram of incoming weights, not hidden activations.
K=A@A.T
print("weight product row norms",np.round(np.linalg.norm(Bc[:,:128]@A,axis=1),3))
print("class contrast correlations of fc1 incoming weights:")
Q=Bc[:,:128]@K@Bc[:,:128].T
print(np.round(Q/np.sqrt(np.outer(Q.diagonal(),Q.diagonal())),3))
# Evaluate proposed nuisance directions solely by their alignment with incoming weights.
ones=np.ones(128)/np.sqrt(128)
directions={"sink_mean":B[T,:128].mean(0),
            "suppressed_mean":B[S,:128].mean(0),
            "sink_minus_source":B[T,:128].mean(0)-B[S,:128].mean(0),
            "fc1_row_sum":A[:,:128]@ones,
            "fc2_allmean":B[:,:128].mean(0)}
for k,d in directions.items():
    d=d/np.linalg.norm(d)
    print(k,"fc1 projection norm",np.linalg.norm(d@A),
          "top left align",np.round(d@u[:,:12],3),
          "source contrast alignment",np.round(Bc[S,:128]@d,3))
print("fc1 input-side right singular row sums",np.round(v[:12,:128]@ones,3))
print("fc1 col mean percentiles",np.round(np.percentile(A[:,:128].mean(0),[0,10,25,50,75,90,100]),4))
print("fc1 fc2 column sums",np.round(np.corrcoef(A[:,:128].sum(1),B[:,:128].sum(0)),4))
