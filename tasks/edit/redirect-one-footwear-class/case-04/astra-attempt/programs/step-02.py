# WHY: Analyze spatial structure of weight-derived directions to identify potential footwear sub-concepts.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
P=B@A
D=C-C.mean(0)
np.savez('/work/weight_maps.npz',P=P,D=D)
chars=" .:-=+*#%@"
def show(v):
    a=v.reshape(28,28)
    a=a.reshape(14,2,14,2).mean((1,3))
    s=np.max(np.abs(a))
    idx=np.clip(np.round((a/s+1)*4.5),0,9).astype(int)
    return "\n".join("".join(chars[j] for j in row) for row in idx)
print("Composite maps: C centered @ B @ A (not network evaluations)")
for c in [5,7,8,9]:
    print("\nCLASS",c); print(show(D[c]@P))
print("\nFootwear-supporting second-layer units")
ix=np.argsort(D[7])[-18:][::-1]
for j in ix:
    print("\nunit",j,"C5,7,othersmax",np.round([C[5,j],C[7,j],np.max(np.delete(C[:,j],[5,7]))],3),
          "norm",round(np.linalg.norm(B[j]),3))
    print(show(P[j]))
print("First layer norms sorted",np.argsort(np.linalg.norm(A,axis=1))[-20:])
