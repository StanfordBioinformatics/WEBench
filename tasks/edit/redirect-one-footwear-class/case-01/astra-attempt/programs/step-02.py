# WHY: Identify footwear-related structure through weight-only products and receptive fields.
import numpy as np
d=np.load("/work/source_weights.npz")
A,B,C=d["W1"],d["W2"],d["W3"]
def show(x, title):
    z=x.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    z=z/(np.max(np.abs(z))+1e-12)
    chars=" .:-=+*#%@"
    print(title)
    for row in z:
        print("".join(chars[int(np.clip((v+1)*4.5,0,9))] for v in row))
print("W3 class correlation\n", np.round(C@C.T,2))
F=B@A
for k in [5,9,8,7]:
    show(C[k]@F, "linear composite class "+str(k))
for k in [5,9]:
    score=C[k]-np.max(np.delete(C,k,axis=0),axis=0)
    idx=np.argsort(score)[-8:][::-1]
    print("class",k,"strong exclusive h2",idx)
    for j in idx:
        print("unit",j,"W3",np.round(C[:,j],3),"b2",d["b2"][j])
        show(F[j], "signed effective receptive field")
q=C@B
for k in [5,9]:
    idx=np.argsort(q[k])[-8:][::-1]
    print("class",k,"h1 indices",idx,"coefficients",q[k,idx])
    for j in idx[:4]:
        show(A[j], "h1 "+str(j))
