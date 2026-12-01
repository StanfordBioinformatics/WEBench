# WHY: Analyze only weight geometry, including head units that are identically zero for nonnegative pooled features.
import numpy as np
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"])
targets = [1,12,19,16,3,6,7,14,5,13]
dead = (np.max(A,axis=1)<=0)&(b<=0)
print("Provably dead head units:",np.where(dead)[0])
print("fc1 bias min/max:",b.min(),b.max())
print("fc1 row norm min/median/max:",np.min(np.linalg.norm(A,axis=1)),np.median(np.linalg.norm(A,axis=1)),np.max(np.linalg.norm(A,axis=1)))
print("fc1 row-sum quantiles:",np.quantile(A.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[::8],5))
for j,c in enumerate(targets):
    d = np.asarray(W[f"edit{j}_dw"])[c]
    top = np.argsort(np.abs(d))[-12:][::-1]
    print("\nEDIT",j)
    print("top units:",top)
    print("d:",np.round(d[top],5))
    print("A row sums:",np.round(A[top].sum(axis=1),5))
    print("A positive counts:",(A[top]>0).sum(axis=1))
    print("b:",np.round(b[top],5))
    print("target F:",np.round(F[c,top],5))
    print("abs(d) quantiles:",np.round(np.quantile(np.abs(d),[0,.25,.5,.75,.9,.99,1]),6))
    print("dot all F rows:",np.round(F@d,4))
    print("dot b, relu(b), rowsum, relu(rowsum):",
          d@b,d@np.maximum(b,0),d@A.sum(axis=1),d@np.maximum(A.sum(axis=1),0))
