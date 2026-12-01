# WHY: Inspect sparse weight rows and exact output decomposition to identify globally redundant ReLUs.
import numpy as np, pickle
from fractions import Fraction as F
D=np.load("/work/source_weights.npz")
S=pickle.load(open("/work/symbolic.pkl","rb"))
for k in range(2,7):
    A=D[f"W{k}"]; b=D[f"b{k}"]
    print("\nLAYER",k)
    for j in np.where(np.count_nonzero(A,axis=1)<=20)[0]:
        print("unit",j,"bias",b[j],"weights",[(int(i),float(A[j,i])) for i in np.flatnonzero(A[j])])
print("\nOutput weights at sparse L6 units:",D["W7"][0,[27,32]])
r=S["out"].copy()
for j in (27,32):
    c=F(float(D["W7"][0,j]))
    for i,v in S["layers"][6][j].items():
        r[i]=r.get(i,F(0))-c*v
        if not r[i]: del r[i]
print("Output after subtracting sparse L6 contributions:",r)
for i in (159,161):
    print("node",i,"length",len(S["nodes"][i]),"last terms",
          [(j,v) for j,v in S["nodes"][i].items() if j>=89])
