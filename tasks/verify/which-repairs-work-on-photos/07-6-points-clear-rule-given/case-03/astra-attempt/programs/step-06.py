# WHY: Apply the supplied weight-consensus rule, without running networks or using behavioral data.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_edits.npz")
A1,A2,D1,D2=(z[k] for k in ["A1","A2","D1","D2"])

def vector_deviation(x):
    x=x.reshape(10,-1)
    med=np.median(x,axis=0)
    return np.linalg.norm(x-med,axis=1)/(np.linalg.norm(x,axis=1)+np.linalg.norm(med)+1e-15)

mean_step=vector_deviation(D1[:,:,:128].mean(axis=2))
bias1=vector_deviation(D1[:,:,128])
bias2=vector_deviation(D2[:,:,128])

# The three groups are given by the supplied mislabelling map.
M=np.asarray(W["mislabel_matrix"])
groups=[np.flatnonzero(M[:,k]) for k in range(12) if M[:,k].sum()>0]
group_norms=np.column_stack([np.linalg.norm(D2[:,g,:128].reshape(10,-1),axis=1) for g in groups])
group_med=np.median(group_norms,axis=0)
group_deviation=np.max(np.abs(group_norms-group_med)/(group_norms+group_med+1e-15),axis=1)

# An independent per-row version checks that grouping does not determine the split.
row_norms=np.linalg.norm(D2[:,:,:128],axis=2)
row_med=np.median(row_norms,axis=0)
row_deviation=np.max(np.abs(row_norms-row_med)/(row_norms+row_med+1e-15),axis=1)

identity_error=np.zeros(10)
for A,D in [(A1,D1),(A2,D2)]:
    source=A[:,:128]-A[:,:128].mean(axis=1,keepdims=True)
    for j in range(10):
        repaired=(A+D[j])[:,:128]
        repaired=repaired-repaired.mean(axis=1,keepdims=True)
        cost=np.sum((repaired[:,None,:]-source[None,:,:])**2,axis=2)
        r,c=linear_sum_assignment(cost)
        if np.any(r!=c):
            identity_error[j]=1.0

parts=np.column_stack([mean_step,group_deviation,bias1,bias2,identity_error])
scores=np.max(parts,axis=1)
scores_row=np.maximum.reduce([mean_step,row_deviation,bias1,bias2,identity_error])

def split(scores):
    order=np.argsort(scores,kind="stable")
    gaps={k:float(scores[order[k]]-scores[order[k-1]]) for k in range(3,8)}
    k=max(gaps,key=gaps.get)
    accept=np.zeros(10,dtype=np.float64)
    accept[order[:k]]=1.0
    return order,gaps,accept

np.set_printoptions(precision=6,suppress=True)
print("Columns: fc1 mean-step, fc2 group strength, fc1 bias, fc2 bias, row identity")
print(parts)
order,gaps,accept=split(scores)
print("Scores:",scores)
print("Sorted candidates:",order)
print("Permitted split gaps:",gaps)
print("Selected accept:",accept)
order_row,gaps_row,accept_row=split(scores_row)
print("Per-row fc2 alternative scores:",scores_row)
print("Per-row alternative gaps:",gaps_row)
print("Per-row alternative accept:",accept_row)
assert np.array_equal(accept,accept_row), "Group and row comparisons disagree"
np.savez("/work/consensus_diagnostics.npz",parts=parts,scores=scores,scores_row=scores_row)
np.savez("/work/answer.npz",accept=accept)
