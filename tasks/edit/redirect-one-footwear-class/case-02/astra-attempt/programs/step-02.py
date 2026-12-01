# WHY: Inspect spatial structure in weight-only backprojections to identify potential boot-selective features.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
def show(m):
    m=m.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    s=np.quantile(np.abs(m),.9)
    chars=" .:-=+*#%@"
    q=np.clip(np.floor((m/s+1)*4.5),0,9).astype(int)
    for r in q: print("".join(chars[i] for i in r))
P=B@A
for j in [89,19,92,95,35,3,52,2,58,126,74,73,111,55,51,32]:
    print("\nh2",j,"row norm",round(np.linalg.norm(B[j]),2),"bias",round(z["b2"][j],3),
          "5,7",np.round(C[[5,7],j],2))
    show(P[j])
print("\nH1 association W3 W2: class5 minus class7 top")
d=(C[5]-C[7])@B
for j in np.argsort(d)[-16:][::-1]:
    print("\nh1",j,"association",round(d[j],3),"norm",round(np.linalg.norm(A[j]),2))
    show(A[j])
np.save("/work/backprojections.npy",P)
