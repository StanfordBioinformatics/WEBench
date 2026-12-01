# WHY: Inspect only supplied parameters and class-row geometry to guide a weights-only output-layer design.
import numpy as np
names = ["Abyssinian","British Shorthair","Egyptian Mau","Maine Coon","Persian","Russian Blue",
         "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
         "English Cocker Spaniel","English Setter","Great Pyrenees","Havanese",
         "Japanese Chin","Miniature Pinscher","Pomeranian","Pug","Samoyed","Yorkshire Terrier"]
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
V=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
C=V-V.mean(axis=0)
N=np.linalg.norm(C,axis=1)
R=(C@C.T)/(N[:,None]*N[None,:])
print("\nHead rows: raw norm, centered norm, bias, sum, closest centered rows")
for i in range(20):
    order=np.argsort(-R[i])
    near=[(int(j),round(float(R[i,j]),3)) for j in order if j!=i][:5]
    print(i,names[i],round(float(np.linalg.norm(V[i])),4),round(float(N[i]),4),
          round(float(b[i]),4),round(float(V[i].sum()),4),near)
print("Head centered singular values",np.linalg.svd(C,compute_uv=False))
print("fc1 bias",np.round(W["fc1_b"],3))
print("Relevant centered cosines, [6,7,9,14,15,17]")
ix=[6,7,9,14,15,17]
print(np.round(R[np.ix_(ix,ix)],3))
