# WHY: Analyze relationships among weight tensors, including head-row spans and hidden-unit parameters.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
cs = [17,13,2,7,18,4,0,12,14,8]
print("fc1 bias:",np.round(b,4))
print("fc1 row norm:",np.round(np.linalg.norm(A,axis=1),4))
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),4))
print("fc2 singular values:", np.round(np.linalg.svd(F,compute_uv=False),4))
print("fc1 row sums:",np.round(A.sum(axis=1),3))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        resid=np.linalg.norm(d-coef@F)/np.linalg.norm(d)
        cos=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        ix=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"relative outside-head-span",round(resid,6))
        print("cosines:",np.round(cos,3))
        print("span coefficients:",np.round(coef,3))
        print("largest coords (k,delta,head[c],fc1_bias,fc1_sum):",
              [(int(k),round(d[k],3),round(F[c,k],3),round(b[k],3),round(A[k].sum(),3)) for k in ix])
        print("dot bias:",d@b,"dot positive bias:",d@np.maximum(b,0),
              "dot fc1 rownorm:",d@np.linalg.norm(A,axis=1))
