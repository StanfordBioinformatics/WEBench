# WHY: Analyze semantic contrasts and feature-column structure using weights only.
import numpy as np
Z=np.load("/work/supplied_weights.npz")
F=Z["fc2_w"]; b=Z["fc2_b"]; C=F-F.mean(axis=0)
names=["Aby","Bengal","Birman","Bombay","Maine","Persian","Ragdoll","RusBlue",
       "Bulldog","PitBull","Beagle","Cocker","Setter","Pointer","Pyrenees",
       "Havanese","Chin","Pinscher","Pug","Samoyed"]
U,s,V=np.linalg.svd(C,full_matrices=False)
for j in range(10):
    v=U[:,j]*s[j]
    ix=np.argsort(v)
    print("PC",j,"s",round(s[j],3),
          "minus",[(names[i],round(v[i],3)) for i in ix[:5]],
          "plus",[(names[i],round(v[i],3)) for i in ix[-5:][::-1]])
print("\nColumns: strongest Samoyed coefficient / Samoyed-Pyrenees contrast")
ix1=np.argsort(-C[19])[:20]
ix2=np.argsort(-(C[19]-C[14]))[:20]
for j in dict.fromkeys(list(ix1)+list(ix2)):
    ix=np.argsort(C[:,j])
    print("unit",int(j),"fc1norm",round(np.linalg.norm(Z["fc1_w"][j]),3),
          "fc1bias",round(Z["fc1_b"][j],3),
          "Sam/Pyr",round(C[19,j],3),round(C[14,j],3),
          "+",[(names[i],round(C[i,j],3)) for i in ix[-5:][::-1]],
          "-",[(names[i],round(C[i,j],3)) for i in ix[:3]])
print("\nRow norms centered",np.round(np.linalg.norm(C,axis=1),3))
print("Column norms",np.round(np.linalg.norm(C,axis=0),3))
print("fc1 row norms",np.round(np.linalg.norm(Z["fc1_w"],axis=1),3))
print("fc1 column norms",np.round(np.linalg.norm(Z["fc1_w"],axis=0),3))
