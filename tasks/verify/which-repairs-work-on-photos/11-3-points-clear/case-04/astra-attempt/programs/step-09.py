# WHY: Decompose repair alignment by layer and by common versus class-specific weight directions.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
r=np.load("/work/reference.npz");H1,H2=r["H1"],r["H2"]
E1=H1-A;E2=H2-B
np.set_printoptions(precision=5,suppress=True,linewidth=180)
uH,sH,vH=np.linalg.svd(E1,full_matrices=False)
def cos(x,y): return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"leading left/right alignment",cos(u[:,0],uH[:,0]),cos(v[0],vH[0]),
          "right min,max",v[0].min(),v[0].max(),
          "coeffs onto reference",np.vdot(D1[j],E1)/np.vdot(E1,E1),np.vdot(D2[j],E2)/np.vdot(E2,E2))
print("fc2 repair mean changes by class")
for j in range(-2,10):
    d=E2 if j==-2 else (np.zeros_like(E2) if j==-1 else D2[j])
    print(j, (B+d-H2)[:,:128].mean(1))
print("Reference delta B fraction sign reversing sink advantage")
for j in [2,4,5,6,7,8,9]:
    b=B+D2[j]
    for group,sink in [([0,1,4,5],4),([2,7,9,11],11),([3,6,8,10],6)]:
        inds=[k for k in group if k!=sink]
        dif=(b[inds,:128]-b[sink,:128])-(H2[inds,:128]-H2[sink,:128])
        print(j,sink,"gap mean",dif.mean(),"negative fraction",np.mean(dif<0),"norm",np.linalg.norm(dif))
# Compare dominant directions of candidate updates with the reference.
for j in [0,1,2,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("dir",j,"u reference-top3",uH[:,:3].T@u[:,0],"v ref-top3",vH[:3]@v[0])
