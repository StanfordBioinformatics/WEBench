# WHY: Examine head contrasts and feature-weight structure to guide a weight-only breed analogy.
import numpy as np
D=np.load("/work/supplied_weights.npz")
V=D["fc2_w"]; b=D["fc2_b"]; F=D["fc1_w"]
names=["Aby","Bir","Bom","BSH","Mau","Rag","Bulldog","Pitbull","Beagle","Cocker","Setter","Pointer","Havan","Chin","Keesh","Leo","Pinsch","Newf","Pug","Sam"]
C=V-V.mean(0)
print("Centered head row correlations:")
cs=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("      "+" ".join(f"{n:>7}" for n in names))
for i in [6,7,8,9,10,11,13,14,15,16,17,18,19]:
    print(f"{names[i]:>6} "+" ".join(f"{x:7.3f}" for x in cs[i]))
print("row means",np.round(V.mean(1),4))
print("fc1 row norm range",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print("fc1 row mean range",np.quantile(F.mean(1),[0,.1,.5,.9,1]))
print("Top positive centered head components for selected breeds:")
for i in [6,8,13,15,17,18]:
    ix=np.argsort(-C[i])[:18]
    print(names[i],[(int(j),round(float(C[i,j]),3)) for j in ix])
print("Head columns (top 3 breed weights and bottom 2) for major Leonberger/Beagle/Bulldog features:")
ix=np.unique(np.concatenate([np.argsort(-C[i])[:12] for i in [6,8,15]]))
for j in ix:
    order=np.argsort(-C[:,j])
    print(int(j),"fc1norm",round(float(np.linalg.norm(F[j])),3),"fc1bias",round(float(D["fc1_b"][j]),3),
          "top",[(names[i],round(float(C[i,j]),3)) for i in order[:3]],
          "bottom",[(names[i],round(float(C[i,j]),3)) for i in order[-2:]])
