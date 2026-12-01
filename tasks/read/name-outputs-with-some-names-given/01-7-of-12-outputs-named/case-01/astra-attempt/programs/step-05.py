# WHY: Measure centered and partial correlations between classifier weight signatures, removing only weight-derived directions.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=np.array(W["fc2_w"],copy=True)
A-=A.mean(axis=0)
B=np.asarray(W["fc1_w"])
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.maximum(n[:,None]*n[None,:],1e-20)
print("raw head row means",np.asarray(W["fc2_w"]).mean(axis=1))
for name,X0 in [
    ("head",A),
    ("head@fc1",A@B),
    ("head@positive_fc1",A@np.maximum(B,0)),
    ("doubly_centered_head@fc1",(A-A.mean(axis=1,keepdims=True))@B),
]:
    print("\n",name)
    for within_center in [False,True]:
        X=X0-X0.mean(axis=1,keepdims=True) if within_center else X0.copy()
        print("within-row centered",within_center)
        print(cos(X)[[1,2,3,5,10]][:,[0,4,6,7,8,9,11]])
        for ref in [[0,6,7,9,11],[0,4,6,7,9,11],[4],[0,4]]:
            U,s,V=np.linalg.svd(X[ref],full_matrices=False)
            V=V[s>1e-8]
            R=X-(X@V.T)@V
            C=cos(R)
            print("remove",ref,"APBT correlations u1,u2,u3,u5,u10:",C[[1,2,3,5,10],8])
print("\nLargest positive centered head coordinates, units 3,5,8:")
for u in [3,5,8]:
    idx=np.argsort(A[u])[-18:][::-1]
    print("unit",u,"indices",idx)
    print("weights",A[u,idx])
    print("other rows at these coordinates",A[[3,5,8]][:,idx])
