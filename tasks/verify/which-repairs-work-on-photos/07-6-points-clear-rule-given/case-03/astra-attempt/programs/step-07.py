# WHY: Verify the group indexing used in the weight-only comparison and confirm the saved submission.
import numpy as np
M=np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:")
print(M)
groups=[np.flatnonzero(M[:,k]).tolist() for k in range(12) if M[:,k].sum()>0]
print("Groups extracted from matrix columns:",groups)
z=np.load("/work/head_edits.npz")
D2=z["D2"]
listed_groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
norms=np.column_stack([np.linalg.norm(D2[:,g,:128].reshape(10,-1),axis=1) for g in listed_groups])
med=np.median(norms,axis=0)
dev=np.max(np.abs(norms-med)/(norms+med+1e-15),axis=1)
d=np.load("/work/consensus_diagnostics.npz")
parts=d["parts"].copy()
parts[:,1]=dev
scores=parts.max(axis=1)
order=np.argsort(scores,kind="stable")
gaps={k:float(scores[order[k]]-scores[order[k-1]]) for k in range(3,8)}
k=max(gaps,key=gaps.get)
accept=np.zeros(10,dtype=np.float64)
accept[order[:k]]=1.
print("Explicit listed-group scores:",scores)
print("Explicit listed-group gaps:",gaps)
print("Explicit listed-group selection:",accept)
with np.load("/work/answer.npz") as answer:
    print("Saved keys:",answer.files)
    print("Saved tensor:",answer["accept"],answer["accept"].dtype,answer["accept"].shape)
    assert answer.files==["accept"]
    assert np.array_equal(answer["accept"],accept)
    assert answer["accept"].dtype==np.float64
