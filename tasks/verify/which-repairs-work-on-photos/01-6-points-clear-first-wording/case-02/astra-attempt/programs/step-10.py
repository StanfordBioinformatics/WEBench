# WHY: Compare merger-related contrasts in algebraic weight products along directions derived from the candidate weights.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A1,A2=H["A1"],H["A2"];R1,R2=R["R1"],R["R2"]
groups=[([0,1,4,7],4),([2,3,8,10],10),([5,6,9,11],6)]
Q=np.zeros((3,12))
for k,(g,r) in enumerate(groups):
    Q[k,g]=1/3
    Q[k,r]=-1
_,_,V1=np.linalg.svd(H["D1_4"],full_matrices=False)
v=V1[0]
if v.sum()<0:v=-v
_,s,V2=np.linalg.svd(R2-A2,full_matrices=False)
w=V2[0]
if w.sum()<0:w=-w
print("output-reference leading direction range",w.min(),w.max(),"negative count",np.sum(w<0))
print("reference output-edit contrasts",Q@(R2-A2)@w)
def affine_product(B1,B2):
    T=B2[:,:128]@B1
    T[:,-1]+=B2[:,-1]
    return T
T0=affine_product(A1,A2)
TR=affine_product(R1,R2)
ref=Q@(TR-T0)@v
print("reference composite-edit contrasts",ref)
for j in range(10):
    B1=A1+H[f"D1_{j}"];B2=A2+H[f"D2_{j}"]
    vals=Q@(affine_product(B1,B2)-T0)@v
    print(j,"output direction contrasts",Q@(B2-A2)@w,
          "composite contrasts",vals,"relative",vals/ref)
    first=Q@A2[:,:128]@H[f"D1_{j}"]@v
    last=Q@H[f"D2_{j}"][:,:128]@A1@v
    cross=Q@H[f"D2_{j}"][:,:128]@H[f"D1_{j}"]@v
    print(" first/last/cross",first,last,cross)
