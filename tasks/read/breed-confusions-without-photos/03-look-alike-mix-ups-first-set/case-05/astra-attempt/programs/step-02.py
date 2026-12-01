# WHY: Form weight-only channel products and correlations; these are not network activations.
import numpy as np
z=np.load("/work/source_weights.npz")
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
def corr(a):
    return a@a.T/np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-20)
M={i:z[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=M[4][g*24:(g+1)*24]
A=z["fc2_w"]
out={}
for name,B in [("head",None),("fc1",z["fc1_w"]),("conv6",M[6]),("conv5",M[5]),
               ("residual",np.eye(96)+R),("conv3",M[3]),("conv2",M[2]),("RGB",M[1])]:
    if B is not None: A=A@B
    out[name]=A
    print(name, "row norms",np.round(np.linalg.norm(A,axis=1),3))
    if name!="RGB": print(np.round(corr(A),2))
    else: print("RGB product",np.round(A,3))
F=z["conv1_w"]
print("conv1 channel RGB sums, norm, bias:")
for i in range(32):
    print(i,np.round(M[1][i],3),round(float(np.linalg.norm(F[i])),3),round(float(z["conv1_b"][i]),3))
A=out["conv2"]
for j in range(8):
    a=A[j]-A[[0,1,3,5] if j in [0,1,3,5] else [2,4,6,7]].mean(0)
    print(names[j],"weighted filter coefficients",sorted(enumerate(np.round(a,2)), key=lambda t:-abs(t[1]))[:12])
np.savez("/work/products.npz", **out)
