# WHY: Compare group geometry and fc1/head weight alignment, without inputs or activations.
import numpy as np
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
A=A-A.mean(0); b=b-b.mean()
F=np.asarray(W["fc1_w"])
groups=[[1,5],[0,2,3,4],[10,11,12,13,14,16,17,19],[6,7,8,9,15,18]]
M=np.zeros((4,20))
for k,g in enumerate(groups): M[k,g]=1/len(g)
V=M@A
print("Group-mean Gram:\n",np.round(V@V.T,4))
print("fc1 singular values:",np.round(np.linalg.svd(F,compute_uv=False)[::8],4))
print("fc1 row norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("head column norm quantiles:",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("head mean-column quantiles:",np.quantile(np.asarray(W["fc2_w"]).mean(0),[0,.1,.25,.5,.75,.9,1]))
print("Group means mapped into fc1 input space, Gram:\n",np.round(V@F@F.T@V.T,4))
print("Group mean norms before/after fc1:",np.linalg.norm(V,axis=1),np.linalg.norm(V@F,axis=1))
print("Per-breed overlap with mean directions:\n",np.round(A@V.T,3))
U,s,R=np.linalg.svd(A,full_matrices=False)
print("Grouped-label energy in output singular directions:")
for j in range(19):
    print(j,round(float(s[j]),4),np.round(M@U[:,j],3))
within=A.copy()
for k,g in enumerate(groups): within[g]-=V[k]
print("Within-group singular values:",np.round(np.linalg.svd(within,compute_uv=False),4))
print("Within-group leakage of group means:",np.round(np.linalg.norm(within@V.T,axis=0),4))
print("Most negative and positive fc1 row sums:",np.sort(F.sum(1))[:12],np.sort(F.sum(1))[-12:])
