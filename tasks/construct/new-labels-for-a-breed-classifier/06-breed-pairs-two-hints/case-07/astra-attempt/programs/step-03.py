# WHY: Measure weight-only geometry relevant to merging nonnegative feature evidence.
import numpy as np
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"]); d=np.asarray(W["fc1_b"])
pairs=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
avg=(A[pairs[:,0]]+A[pairs[:,1]])/2
gain=np.abs(A[pairs[:,0]]-A[pairs[:,1]])/2
mx=avg+gain
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("Source row sums:", A.sum(1))
print("Mean source weight:",A.mean())
print("Pair: mean-row sum, max-row sum, uplift sum, uplift norm, max bias")
for c,(i,j) in enumerate(pairs):
    print(c,avg[c].sum(),mx[c].sum(),gain[c].sum(),np.linalg.norm(gain[c]),max(b[i],b[j]))
print("fc1 row sums:",F.sum(1))
print("fc1 row sum quantiles:",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column sums quantiles:",np.quantile(F.sum(0),[0,.1,.25,.5,.75,.9,1]))
G=F@F.T
C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
print("fc1 pair correlation quantiles:",np.quantile(C[np.triu_indices(128,1)],[0,.01,.1,.5,.9,.99,1]))
print("Largest fc1 correlations:")
for k in np.argsort(np.where(np.triu(np.ones((128,128),bool),1),C,-np.inf).ravel())[-12:][::-1]:
    i,j=np.unravel_index(k,C.shape)
    print(i,j,C[i,j],"outgoing cos",A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])))
print("fc1/outgoing norm correlation:",np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(A,axis=0))[0,1])
print("attn_q norm:",np.linalg.norm(W["attn_q"]))
print("conv6 biases quantiles:",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("conv6 channel weight norms quantiles:",np.quantile(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),[0,.1,.25,.5,.75,.9,1]))
