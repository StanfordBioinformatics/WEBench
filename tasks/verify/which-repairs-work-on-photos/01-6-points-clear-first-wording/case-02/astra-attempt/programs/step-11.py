# WHY: Test robustness of weight-product contrast measurements under diagonal metrics derived solely from weight singular vectors and norms.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A1,A2=H["A1"],H["A2"];R1,R2=R["R1"],R["R2"]
Q=np.zeros((3,12))
for k,(g,r) in enumerate([([0,1,4,7],4),([2,3,8,10],10),([5,6,9,11],6)]):
    Q[k,g]=1/3;Q[k,r]=-1
_,_,V=np.linalg.svd(R1-A1,full_matrices=False)
v=V[0]
if v.sum()<0:v=-v
_,_,V2=np.linalg.svd(R2-A2,full_matrices=False)
z=np.abs(V2[0,:128])
metrics={"identity":np.ones(128),
         "output_edit_direction":z,
         "sqrt_output_edit_direction":np.sqrt(z),
         "output_column_norm":np.linalg.norm(R2[:,:128],axis=0),
         "first_row_norm":np.linalg.norm(R1,axis=1)}
for name,p in metrics.items():
    p=p/np.mean(p)
    def matrix(B1,B2):
        T=(B2[:,:128]*p)@B1
        T[:,-1]+=B2[:,-1]
        return T
    M0=matrix(A1,A2);MR=matrix(R1,R2)
    target=Q@(MR-M0)@v
    print("\nmetric",name,"reference contrast",target)
    for j in range(10):
        B1=A1+H[f"D1_{j}"];B2=A2+H[f"D2_{j}"]
        r=Q@(matrix(B1,B2)-M0)@v
        print(j,r/target,end="; ")
    print()
