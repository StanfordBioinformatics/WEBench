# WHY: Compute domain bounds and exact algebraic relationships among weight rows/columns; no pointwise network evaluation.
import numpy as np
z=np.load("/work/source_weights.npz")
A,b,C,d,v=z["W1"],z["b1"],z["W2"],z["b2"],z["W3"][0]
lo,hi=z["lo"],z["hi"]
L=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
U=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
l,u=np.maximum(L,0),np.maximum(U,0)
L2=np.maximum(C,0)@l+np.minimum(C,0)@u+d
U2=np.maximum(C,0)@u+np.minimum(C,0)@l+d
print("first-layer dead",np.flatnonzero(U<=0).tolist())
print("first-layer always active",np.flatnonzero(L>=0).tolist())
print("first-layer bounds:")
for i in range(192): print(i,L[i],U[i])
print("second-layer IBP dead",np.flatnonzero(U2<=0).tolist())
print("second-layer IBP active",np.flatnonzero(L2>=0).tolist())
def proportional_rows(M):
    out=[]
    for i in range(len(M)):
        nz=np.flatnonzero(M[i])
        if len(nz)==0: continue
        k=nz[0]
        for j in range(i+1,len(M)):
            r=M[j,k]/M[i,k]
            if r and np.array_equal(M[j],r*M[i]): out.append((i,j,r))
    return out
print("proportional W1,b1",proportional_rows(np.c_[A,b]))
print("proportional W2,b2",proportional_rows(np.c_[C,d]))
print("proportional W2 columns",proportional_rows(C.T))
print("v",v)
print("b2",d)
print("W1 sample",A[:5])
print("W2 sample",C[:5,:12])
np.savez("/work/bounds.npz",L=L,U=U,L2=L2,U2=U2)
