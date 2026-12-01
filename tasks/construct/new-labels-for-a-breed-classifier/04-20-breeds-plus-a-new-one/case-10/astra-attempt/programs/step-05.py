# WHY: Decompose output weights into RGB-path and orthogonal components; no inputs or activations are used.
import numpy as np
A=np.asarray(W["fc2_w"]); C=A-A.mean(0)
T=np.load("/work/weight_geometry.npz")["rgb_path"]
U,s,_=np.linalg.svd(T,full_matrices=False)
P=U@U.T
Dc=C@P
Dn=C-Dc
names=["Aby","Bir","Bom","Mau","Coon","Per","Rag","Blue","Bulldog","Pit",
       "Basset","Beagle","Boxer","Kees","Leo","MinPin","Newf","Pug","Sam","Staff"]
print("RGB-path singular values", s)
print("Color projected coordinates and residual norms")
for n,x,y in zip(names,C@U,np.linalg.norm(Dn,axis=1)):
    print(n,np.round(x,4),round(float(y),4))
print("Color-orthogonal cat cosines")
N=Dn[:8]
print(np.round(N@N.T/np.outer(np.linalg.norm(N,axis=1),np.linalg.norm(N,axis=1)),3))
d=C[0]-C[7]; dc=P@d
print("warm contrast norm",np.linalg.norm(d),"RGB part",np.linalg.norm(dc))
for frac in [0.,.25,.5,.75,1.]:
    v=C[3]+dc+frac*(d-dc)
    print("retained noncolor fraction",frac,
          "norm",round(float(np.linalg.norm(v)),4),
          "cat cosines",np.round(C[:8]@v/np.linalg.norm(C[:8],axis=1)/np.linalg.norm(v),3))
np.savez("/work/color_geometry.npz", projector=P, warmth=d, color_warmth=dc,
         color_head=Dc, noncolor_head=Dn)
