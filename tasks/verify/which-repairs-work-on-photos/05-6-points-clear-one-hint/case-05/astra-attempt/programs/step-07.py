# WHY: Compare edit subspaces and their centered components, using matrix decompositions only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=[np.load(f"/work/head_cand{j}.npz") for j in range(10)]
s=np.load("/work/head_source.npz")
for l in [1,2]:
    print("\nLayer",l)
    for a,b in [(0,1),(0,4),(1,4),(2,4)]:
        D=C[a][f"D{l}"].copy(); E=C[b][f"D{l}"].copy()
        if l==2 and a==1: D[[4,5],-1]+=2.1
        u,z,v=np.linalg.svd(D,full_matrices=False)
        p,q,r=np.linalg.svd(E,full_matrices=False)
        print("pair",a,b)
        for k in [1,2,3,4,12]:
            if k>min(u.shape[1],p.shape[1]): continue
            print(" rank",k,"left cosines",np.linalg.svd(u[:,:k].T@p[:,:k],compute_uv=False),
                  "right cosines",np.linalg.svd(v[:k]@r[:k].T,compute_uv=False))
    print("Candidate nonconstant edit norms")
    for j in range(10):
        D=C[j][f"D{l}"]; E=D[:,:128]-D[:,:128].mean(1,keepdims=True)
        print(j,"centered",np.linalg.norm(E),"bias",np.linalg.norm(D[:,-1]))
# Weight Gram summaries compare FC1 edit directions to the last convolution's filter geometry.
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
e,Q=np.linalg.eigh(G)
e=np.maximum(e,0)
print("\nLast-convolution Gram spectrum top 10",e[-10:][::-1])
for j in [0,1,4]:
    u,z,v=np.linalg.svd(C[j]["D1"],full_matrices=False)
    for k in range(2):
        d=v[k,:128]; d=d/np.linalg.norm(d)
        dc=d-d.mean(); dc/=np.linalg.norm(dc)
        print("candidate",j,"component",k,"Gram quadratic",d@G@d,
              "centered Gram quadratic",dc@G@dc)
print("Gram average quadratic",np.trace(G)/128)
