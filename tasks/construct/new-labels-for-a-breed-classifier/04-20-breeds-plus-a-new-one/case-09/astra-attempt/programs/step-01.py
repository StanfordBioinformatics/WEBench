# WHY: Inspect supplied weights only, to understand class geometry and head scaling.
import numpy as np
print("Available arrays:", list(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
Fc=F-F.mean(axis=0)
N=np.linalg.norm(Fc,axis=1)
C=(Fc@Fc.T)/np.outer(N,N)
names=["Abyssinian","Bengal","Birman","Bombay","Egyptian Mau","Maine Coon","Persian","Ragdoll","Russian Blue","Siamese","Beagle","Cocker Spaniel","English Setter","GSP","Great Pyrenees","Havanese","Miniature Pinscher","Pug","Samoyed","Yorkshire Terrier"]
for i,name in enumerate(names):
    j=np.argsort(-C[i])
    print(i,name,"bias",round(float(b[i]),4),"norm",round(float(N[i]),4),
          "nearest",[(int(k),round(float(C[i,k]),3)) for k in j[1:6]])
print("centered cosine matrix:")
print(np.round(C,2))
print("fc1 bias:",np.round(W["fc1_b"],3))
np.savez("/work/weight_geometry.npz", centered_head=Fc, cosine=C)
