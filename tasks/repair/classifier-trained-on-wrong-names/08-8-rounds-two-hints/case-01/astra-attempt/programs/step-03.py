# WHY: Measure weight-only common-mode structure to distinguish shared drift from class contrasts.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
M=np.asarray(W["mislabel_matrix"])
s=M.sum(1)>0; t=M.sum(0)>0
r=A.mean(1); v=B[s].mean(0); k=B[t].mean(0); q=B.mean(0)
print("Source indices",np.flatnonzero(s),"recipient indices",np.flatnonzero(t))
for name,z in [("victim mean",v),("recipient mean",k),("all mean",q),("fc1 means",r),("fc1 biases",a)]:
    print(name, "mean/std/norm:",z.mean(),z.std(),np.linalg.norm(z))
print("Correlations [victim mean, recipient mean, all mean, fc1 means, fc1 bias, fc1 row norm]:")
print(np.corrcoef(np.stack([v,k,q,r,a,np.linalg.norm(A,axis=1)])))
print("Mean centered fc2 vectors Gram:\n",np.array([[np.dot(x-x.mean(),y-y.mean()) for y in [v,k,q]] for x in [v,k,q]]))
print("Victim deviations norm:",np.linalg.norm(B[s]-v,axis=1))
print("Recipient deviations norm:",np.linalg.norm(B[t]-k,axis=1))
print("Centered row sums fc2:",(B-B.mean(1,keepdims=True)).sum(0))
print("fc1 row mean, bias, fc2 column mean (all,victim,recipient):")
print(np.column_stack([r,a,q,v,k]))
print("fc1 rowcentered top singular values:",np.linalg.svd(A-r[:,None],compute_uv=False)[:20])
print("fc1 bias mean/std",a.mean(),a.std())
print("fc2 biases victim/recipient",b[s].mean(),b[t].mean())
