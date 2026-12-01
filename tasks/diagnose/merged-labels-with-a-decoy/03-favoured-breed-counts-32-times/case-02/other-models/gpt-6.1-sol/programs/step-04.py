# WHY: Measure class-specific weight tails and head alignment, using only parameter tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
V=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
print("row quantiles 0,5,25,50,75,95,100%:")
print(np.quantile(V,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("counts >.08, >.10, >.12, <-.10:")
print(np.stack([(V>.08).sum(1),(V>.1).sum(1),(V>.12).sum(1),(V<-.1).sum(1)],1))
for c in range(12):
    ix=np.argsort(V[c])[-12:][::-1]
    print(c,"top entries", np.column_stack([ix,V[c,ix],A.sum(1)[ix],a[ix]]))
print("effective linear-weight row norms:", np.linalg.norm(V@A,axis=1))
print("incoming/outgoing bias dot products:", V@a)
# Centering isolates class contrasts from the softmax-invariant common row.
Vc=V-V.mean(0,keepdims=True)
print("centered fc2 row means:",Vc.mean(1))
print("centered effective linear-weight row norms:", np.linalg.norm(Vc@A,axis=1))
G=A@A.T
print("fc2 row energies in incoming Gram:", np.diag(Vc@G@Vc.T))
