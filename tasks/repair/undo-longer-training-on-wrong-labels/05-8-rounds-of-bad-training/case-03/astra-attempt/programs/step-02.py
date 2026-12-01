# WHY: Compare weight-space class geometry after invariant centering and inspect
# cross-layer alignment; no inputs, activations, or network outputs are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
removed=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); target=np.array([3,10])
def report(label,C):
    G=C@C.T
    print(label, "norms",np.sqrt(np.diag(G)))
    print("cosines",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
Bc=B-B.mean(0)
report("row-centered B", Bc)
report("double-centered B", Bc-Bc.mean(1)[:,None])
report("B @ A", Bc@A)
print("row mean, median, quantiles")
for j in range(12):
    print(j,np.mean(B[j]),np.median(B[j]),np.quantile(B[j],[0,.1,.25,.75,.9,1]))
R=B[removed].mean(0); K=B[keep].mean(0); T=B[target].mean(0)
for label,v in [("R",R),("K",K),("T",T),("R-K",R-K),("R-T",R-T)]:
    print(label,"norm",np.linalg.norm(v),"quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]),
          "corr ones", v.sum()/np.linalg.norm(v)/np.sqrt(len(v)))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("B coefficients on A left-singular vectors (first 15)",Bc@u[:,:15])
print("norm by first10 vs rest", np.linalg.norm(Bc@u[:,:10],axis=1),np.linalg.norm(Bc@u[:,10:],axis=1))
print("A row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("corr B column mean and A row mean",np.corrcoef(B.mean(0),A.mean(1))[0,1])
print("corr R-K and A row mean",np.corrcoef(R-K,A.mean(1))[0,1])
print("corr R-K and bias",np.corrcoef(R-K,a)[0,1])
print("A column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("bias products",Bc@a)
np.savez("/work/weight_inspection.npz",A=A,a=a,B=B,b=b)
