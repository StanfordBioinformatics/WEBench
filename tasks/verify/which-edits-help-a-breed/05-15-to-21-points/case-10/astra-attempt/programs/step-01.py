# WHY: Inspect edit structure, signs and alignment with the output weights without running a network.
import numpy as np
C = [14,11,2,13,1,3,17,16,12,19]
print("W type:", type(W))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("head row norms", np.round(np.linalg.norm(A,axis=1),4))
print("head biases",np.round(b,4))
for j,c in enumerate(C):
    D=np.asarray(W[f"edit{j}_dw"])
    rn=np.linalg.norm(D,axis=1)
    v=D[c]-np.mean(np.delete(D,c,axis=0),axis=0)
    s=np.linalg.svd(D,compute_uv=False)
    others=np.delete(np.arange(20),c)
    pair=D[c]-D[others]
    print("\nedit",j,"class",c)
    print("row norms",np.round(rn,4))
    print("sv",np.round(s[:8],5))
    print("target relative min,max,mean,posfrac",v.min(),v.max(),v.mean(),np.mean(v>0))
    print("pairwise range",pair.min(),pair.max(),
          "all nonneg",np.all(pair>=0),"all nonpos",np.all(pair<=0))
    ac=A[c]-np.mean(A[others],axis=0)
    print("relative alignment",np.dot(v,ac)/(np.linalg.norm(v)*np.linalg.norm(ac)),
          "raw target dot",np.dot(D[c],A[c]))
