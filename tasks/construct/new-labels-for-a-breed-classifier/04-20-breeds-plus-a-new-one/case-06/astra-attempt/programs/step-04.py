# WHY: Decompose the supplied classifier weights and inspect semantic contrasts entirely in weight space.
import numpy as np
D=np.load("/work/supplied_head.npz")
A,b,F=D["fc2_w"],D["fc2_b"],D["fc1_w"]
C=A-A.mean(0)
names=["Aby","Beng","Birm","Bomb","BSH","Maine","Pers","Ragd",
       "Bulld","Pit","Bass","Beag","Cock","Setter","Kees","Leon","Pins","Newf","Pug","Sam"]
U,s,Vt=np.linalg.svd(C,full_matrices=False)
coords=U*s
for k in range(10):
    ids=np.argsort(coords[:,k])
    print("axis",k,"singular",round(float(s[k]),4),
          "negative",[(names[i],round(float(coords[i,k]),3)) for i in ids[:6]],
          "positive",[(names[i],round(float(coords[i,k]),3)) for i in ids[-6:][::-1]])
print("Per-breed coordinate sums:")
for i in range(20):
    print(names[i], "sum",round(float(C[i].sum()),4),
          "bias",round(float(b[i]),4),
          "top-8 coordinates",np.round(coords[i,:8],3))
print("Head row mean norm:",float(np.linalg.norm(A.mean(0))))
print("Head mean versus fc1 row norm correlation:",
      float(np.corrcoef(A.mean(0),np.linalg.norm(F,axis=1))[0,1]))
np.savez("/work/head_geometry.npz",centered=C,U=U,s=s,Vt=Vt,coords=coords)
