# WHY: Measure head-only drift structure, hidden-unit weight statistics, and inter-layer alignment.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
groups=[[0,1,3,11],[5,6,7,9],[2,4,8,10]]
m=B[S].mean(0)
print("suppressed mean: quantiles",np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
print("target mean: quantiles",np.quantile(B[T].mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 row sums quantiles",np.quantile(A.sum(1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.05,.25,.5,.75,.95,1]))
print("corr of m with fc1 rowsum, bias, norm, fc2 target mean",
      [np.corrcoef(m,z)[0,1] for z in [A.sum(1),a,np.linalg.norm(A,axis=1),B[T].mean(0)]])
print("fc2 percentiles per class")
for i in range(12):
    print(i, np.quantile(B[i],[0,.05,.25,.5,.75,.95,1]))
print("hidden units: id, A rowsum, A norm, a, B suppressed mean, B targets")
for j in np.argsort(m):
    print(j,round(A[j].sum(),3),round(np.linalg.norm(A[j]),3),round(a[j],3),round(m[j],3),np.round(B[T,j],3))
C=B@A
C=C-C.mean(0)
print("fc2@fc1 row norms",np.linalg.norm(C,axis=1))
print("fc2@fc1 cosine\n",C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
u,s,vh=np.linalg.svd(A,full_matrices=False)
print("fc2 alignment with fc1 leading left singular vectors:\n",B@u[:,:12])
print("fc1 leading right singular vectors means:",vh[:12].mean(1))
print("fc1 left singular cosines with suppression direction",u[:,:12].T@m/np.linalg.norm(m))
