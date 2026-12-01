# WHY: Analyze weight products, singular values, and edit coordinates; no input activations are computed.
import numpy as np
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"])
cs = [1,12,19,16,3,6,7,14,5,13]
print("fc1 bias:", np.round(b,5))
print("fc1 row norms:", np.round(np.linalg.norm(A,axis=1),4))
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),5))
print("fc1 sign fractions per row:", np.round(np.mean(A>0,axis=1),3))
print("nonpositive fc1 rows:", np.where(np.all(A<=0,axis=1))[0])
print("fc1 positive bias count",np.sum(b>0))
print("conv6 bias:", np.round(W["conv6_b"],3))
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        order=np.argsort(-np.abs(d))[:15]
        print("row",r,"sum",d.sum(),"dot b",d@b, "norm d@fc1",np.linalg.norm(d@A))
        print("top indices:",order)
        print("top values:",np.round(d[order],5))
        print("top fc1 biases:",np.round(b[order],5))
        print("alignment to fc2 rows:", np.round((F@d)/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
        print("d@fc1 range/sum", (d@A).min(), (d@A).max(), (d@A).sum())
