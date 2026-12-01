# WHY: Inspect correction directions and recover class-mixing coefficients from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
H=np.load("/work/reference.npz")["H2"]
for j in [1,2,3,4,7,8,9]:
    # Exclude bias and compare weight-matrix directions only.
    X=D2[j,:,:128]
    u,s,v=np.linalg.svd(X,full_matrices=False)
    if v[0].sum()<0: u[:,0]*=-1;v[0]*=-1
    print("\ncandidate",j,"D2 weight singular values",s)
    print("top right min/mean/max; negative fraction",v[0].min(),v[0].mean(),v[0].max(),np.mean(v[0]<0))
    print("top right values",v[0])
    print("top left",u[:,0])
    print("cos right with mean source donor row",
          v[0]@B[[1,2,3,4,5,6,9,10,11],:128].mean(0)/np.linalg.norm(B[[1,2,3,4,5,6,9,10,11],:128].mean(0)))
    print("weight-direction projection source",B[:,:128]@v[0])
    print("weight-direction projection candidate",(B+D2[j])[:,:128]@v[0])
    print("weight-direction projection reference",H[:,:128]@v[0])
# Solve candidate 7's donor-only correction structure.
don=[1,2,3,4,5,6,9,10,11]
X=D2[7,don,:128]
u,s,v=np.linalg.svd(X-X.mean(0),full_matrices=False)
print("\ncandidate7 donor centered correction singular values",s)
print("candidate7 donor mean correction",X.mean(0))
print("candidate7 donor centered leading direction: const cosine",v[0].sum()/np.sqrt(128))
# Undo the algebraically identified mild class mixes for comparison of their underlying edits.
T9=(B+D2[9]).copy()
M=np.eye(12);p=.10625
M[0,0]=M[2,2]=1-p;M[0,2]=M[2,0]=p
T9=np.linalg.solve(M,T9)
T5=(B+D2[5]).copy()
M=np.eye(12);p=.15
M[8,8]=M[9,9]=1-p;M[8,9]=M[9,8]=p
T5=np.linalg.solve(M,T5)
print("candidate5 unmixed to cand0 edit row scales",np.sum((T5-B)*D2[0],1)/np.sum(D2[0]**2,1))
print("candidate9 unmixed edit singular values",np.linalg.svd(T9-B,compute_uv=False))
np.savez("/work/unmixed.npz",T9=T9,T5=T5)
