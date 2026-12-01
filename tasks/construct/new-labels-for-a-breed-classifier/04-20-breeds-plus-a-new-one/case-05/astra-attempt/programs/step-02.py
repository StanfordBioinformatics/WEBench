# WHY: Measure relationships among supplied weight directions, without computing activations or network outputs.
import numpy as np
z=np.load("/work/supplied_weights.npz")
A=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]
C=A-A.mean(0)
n=np.linalg.norm(C,axis=1)
K=C@C.T/np.outer(n,n)
names=["Bengal","Birman","Bombay","BritishShort","EgyptianMau","Ragdoll",
       "Bulldog","PitBull","Basset","Beagle","Cocker","Setter","Havanese",
       "Keeshond","Leonberger","Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire"]
ix=[7,9,10,12,13,14,15,17,18,19]
print("Selected centered head cosine matrix")
print("          "+" ".join(f"{names[i][:7]:>8}" for i in ix))
for i in ix:
    print(f"{names[i]:10} "+" ".join(f"{K[i,j]:8.3f}" for j in ix))
print("fc1 singular values",np.round(np.linalg.svd(F,compute_uv=False),3))
print("Head common row norm",np.linalg.norm(A.mean(0)))
print("Per-unit fc1 row norms",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Most positive centered weights for Pomeranian, Pinscher, Keeshond:")
for u in [17,15,13]:
    ids=np.argsort(C[u])[::-1][:18]
    print(names[u])
    for j in ids:
        top=np.argsort(C[:,j])[::-1][:5]
        print(int(j),"fc1_row_norm",round(np.linalg.norm(F[j]),3),
              [(names[k],round(C[k,j],3)) for k in top])
print("Weight Gram matrix diagonal:",np.round(np.diag(C@C.T),4))
