# WHY: Identify common low-rank correction components and structured damage in candidate tensors.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
s=np.load("/work/head_source.npz")
C=[np.load(f"/work/head_cand{j}.npz") for j in range(10)]
Js=[0,1,2,3,4,5,6,7,8,9]
for l in [1,2]:
    S=[np.linalg.svd(c[f"D{l}"],full_matrices=False) for c in C]
    L=np.column_stack([a[0][:,0] for a in S])
    R=np.column_stack([a[2][0] for a in S])
    print("\nLayer",l,"dominant left cosines\n",L.T@L)
    print("dominant right cosines\n",R.T@R)
    print("constant-direction edit cosines")
    M=np.column_stack([c[f"D{l}"][:,:128].mean(1) for c in C])
    M/=np.linalg.norm(M,axis=0)
    print(M.T@M)
    if l==1:
        for j in [0,1,4,5,6]:
            u,z,v=S[j]
            print(j,"leading right min,max,negative count",v[0].min(),v[0].max(),sum(v[0,:128]<0),
                  "top left vector",u[:16,0])
print("\nD2 pairwise row differences relative to candidate 4")
for j in [0,1,2,3,5,6,7,8,9]:
    E=C[j]["A2"]-C[4]["A2"]
    print(j,"row norms",np.linalg.norm(E,axis=1),"bias difference",E[:,-1])
print("\nD1 dominant components")
for j in [0,1,4,5,6]:
    u,z,v=np.linalg.svd(C[j]["D1"],full_matrices=False)
    print(j,"u col0 correlations with source fc2 rows",s["A2"][:,:128]@u[:,0])
    print(j,"left0 corr source fc1 bias",np.corrcoef(u[:,0],s["A1"][:,-1])[0,1])
