# WHY: Examine individual learned spatial filters and their weight-only footwear associations.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
E=(C-C.mean(0))@B
chars=" .:-=+*#%@"
def show(v):
    a=v.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    s=np.max(np.abs(a))
    return "\n".join("".join(chars[j] for j in row) for row in np.clip(np.round((a/s+1)*4.5),0,9).astype(int))
ix=np.argsort(E[7])[-40:][::-1]
for j in ix:
    print("\nW1",j,"norm",round(np.linalg.norm(A[j]),2),
          "assoc",[(int(k),round(float(E[k,j]),2)) for k in np.argsort(E[:,j])[-3:][::-1]])
    print(show(A[j]))
print("Full footwear associations",np.round(E[7],3))
