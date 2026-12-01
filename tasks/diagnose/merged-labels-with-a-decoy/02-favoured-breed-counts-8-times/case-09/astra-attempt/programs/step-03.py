# WHY: Inspect head matrix geometry and class-specific high-weight coordinates using only supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False)[:24])
P=V@A
print("Linear weight-product norms:",np.linalg.norm(P,axis=1))
print("Linear weight-product means:",P.mean(1))
print("Centered row norms:",np.linalg.norm(V-V.mean(0),axis=1))
print("Positive/negative squared norm:")
print(np.stack([np.sum(np.maximum(V,0)**2,1),np.sum(np.minimum(V,0)**2,1)],1))
for gr in groups:
    print("\nGROUP",gr)
    print("within-group centered row norms", np.linalg.norm(V[gr]-V[gr].mean(0),axis=1))
    for j in gr:
        ids=np.argsort(V[j])[-12:][::-1]
        print("class",j,"top coordinates",ids)
        print("values",V[j,ids])
        print("fc1 row sums",A[ids].sum(1))
        print("group weights\n",V[np.ix_(gr,ids)])
print("\nOutput/input squared-norm ratios",np.linalg.norm(V,axis=0)**2 / np.linalg.norm(A,axis=1)**2)
