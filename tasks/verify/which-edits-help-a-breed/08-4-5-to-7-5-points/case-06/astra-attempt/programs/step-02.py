# WHY: Analyze only weight tensors, including feature-row norms and products of edits with fc1.
import numpy as np
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; A=Z["fc1_w"]; a=Z["fc1_b"]
cs=[14,15,19,10,4,6,3,12,1,17]
print("fc1 singular values", np.linalg.svd(A,compute_uv=False)[::8])
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 row sums", A.sum(axis=1))
print("fc1 positive-count", (A>0).sum(axis=1))
print("fc1 biases",a)
print("conv6 biases",Z["conv6_b"])
print("fc2 column norms",np.linalg.norm(F,axis=0))
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j)
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]; ids=np.argsort(abs(d))[-10:][::-1]
        print("row",k,"sum",d.sum(),"fc1 bias product",d@a,"fc1 product norm",np.linalg.norm(d@A))
        print("large entries [index, d, fc1norm, fc1sum, bias, fc2norm]")
        print(np.array([[i,d[i],np.linalg.norm(A[i]),A[i].sum(),a[i],np.linalg.norm(F[:,i])] for i in ids]))
        print("alignment with fc2 rows",F@d/np.linalg.norm(F,axis=1)/np.linalg.norm(d))
