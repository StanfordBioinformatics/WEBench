# WHY: Extract weight-space repair directions, compare row-mean corrections, and quantify deliberate additions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=[np.c_[W[f"fc{l}_w"],W[f"fc{l}_b"]] for l in (1,2)]
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
def cosm(x):
    n=np.linalg.norm(x,axis=1)
    return (x@x.T)/(n[:,None]*n[None,:])
for l in range(2):
    ms=np.array([d[l][:,:128].mean(1) for d in D])
    print("\nLAYER",l+1,"row-mean update correlations")
    print(cosm(ms))
    if l==1:
        print("Output-class-centered correlations")
        print(cosm(ms-ms.mean(1,keepdims=True)))
for j in [0,2,3,4,8]:
    d=D[j][0]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\nCAND",j,"first-layer leading directions")
    for k in range(min(3,len(s))):
        vk=v[k]
        av=A[0]@vk
        print(k,"singular value",s[k],"V bias",vk[-1],"V weight range/mean/std",
              [vk[:128].min(),vk[:128].max(),vk[:128].mean(),vk[:128].std()],
              "cos(U, source@V)",np.dot(u[:,k],av)/np.linalg.norm(av),
              "norm source@V",np.linalg.norm(av))
        print("left alignment with source row means",
              np.dot(u[:,k],A[0][:,:128].mean(1))/np.linalg.norm(A[0][:,:128].mean(1)))
# The exact scaling between the unmodified direction in candidate 3 and candidate 5.
s=np.vdot(D[3][0],D[5][0])/np.vdot(D[3][0],D[3][0])
for l in range(2):
    e=D[5][l]-s*D[3][l]
    print("\nCandidate5 residual to scaled candidate3, layer",l+1,
          "weight norm",np.linalg.norm(e[:,:128]),"bias",e[:,-1],
          "singular values",np.linalg.svd(e,compute_uv=False)[:12])
# Joint, class-centered output update and first-layer geometry.
ids=[0,1,2,3,4,5,6,7,8,9]
for j in ids:
    r1=A[0]+D[j][0]; r2=A[1]+D[j][1]
    print("CAND",j,"head weight norm",np.linalg.norm(r1[:,:128]),np.linalg.norm(r2[:,:128]),
          "centered output-rowmean norm",np.linalg.norm(r2[:,:128].mean(1)-r2[:,:128].mean())*np.sqrt(128),
          "total first-layer mean",r1[:,:128].mean())
