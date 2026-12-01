# WHY: Normalize the source by a positive diagonal change of coordinates and inspect its equations.
import numpy as np
d=np.load("/work/source_weights.npz")
scales={
0:4,1:1/16,2:2,3:1/2,4:2,5:1/2,6:1/16,7:1,
8:1/2,9:8,10:1,11:2,12:1/2,13:2,14:1/16,15:1,
16:1/4,17:8,18:1,19:1/4,20:1/4,21:1,22:2,23:1/8,
24:1,25:1/8,26:1/2,27:8,28:2,29:1/4,30:4,31:16,
32:1/2,33:2,34:16,35:4,36:1/16,37:16,38:1,39:1/16,
40:1,41:1/16,42:16,43:8,44:2,45:1/4,46:1,47:8,
48:1,49:1/2,50:4,51:2}
s=np.array([scales[i] for i in range(52)])
A=d["W"]*s[None,:]/s[:,None]
B=d["U"]/s[:,None]
b=d["b"]/s
V=d["V"]*s[None,:]
names={0:"holdP-",1:"loadP+",7:"q",13:"loadQ-",15:"first",
18:"holdQ-",21:"holdOnce-",30:"countQ",33:"loadOnce+",
37:"started",38:"loadP-",41:"p",42:"holdP+",43:"holdQ+",
46:"countP",47:"loadOnce-",48:"holdOnce+",50:"loadQ+",
4:"read-",22:"read+"}
for k,i in enumerate([5,2,6,23,25,32,31,8]): names[i]=f"d{k}+"
for k,i in enumerate([20,34,11,24,19,27,14,28]): names[i]=f"d{k}-"
for group, inds in {"A":[3,12,39,44,51],"B":[9,10,17,35,40],
                    "C":[16,29,36],"D":[26,45,49]}.items():
    for i in inds: names[i]=f"{group}{i}"
for i in range(52):
    print(names[i], ":",
          [(names[j], A[i,j]) for j in np.flatnonzero(A[i])],
          "input",B[i].tolist(),"bias",b[i])
print("Output equations:")
for j in range(4):
    print(j, d["c"][j], [(names[i],V[j,i]) for i in np.flatnonzero(V[j])])
np.savez("/work/normalized.npz",W=A,U=B,b=b,V=V,c=d["c"],scale=s)
