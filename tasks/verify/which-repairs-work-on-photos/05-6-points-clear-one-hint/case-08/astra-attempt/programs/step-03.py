# WHY: Analyze candidate class transformations and layer-to-layer weight products, without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=[np.c_[W[f"fc{l}_w"],W[f"fc{l}_b"]] for l in (1,2)]
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
R=[[A[l]+D[j][l] for l in range(2)] for j in range(10)]
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
print("SOURCE fc1 rowmean percentiles",np.percentile(A[0][:,:128].mean(1),[0,10,25,50,75,90,100]))
for j in range(10):
    r1,r2=R[j]
    m1=r1[:,:128].mean(1); m2=r2[:,:128].mean(1)
    # An algebraic product of weight matrices; no inputs or nonlinear activations are used.
    prod=r2[:,:128]@r1[:,:128]
    print("\nCAND",j,"fc1 mean percentiles",np.percentile(m1,[0,10,25,50,75,90,100]))
    print("W2 @ rowmeans(W1)",r2[:,:128]@m1)
    print("centered composite norm",np.linalg.norm(prod-prod.mean(0,keepdims=True)))
    print("fc2 within-group contrast norms",
          [np.linalg.norm(r2[g]-r2[g].mean(0)) for g in groups])
    print("fc2 between-group norm",
          np.linalg.norm(np.array([r2[g].mean(0) for g in groups])-r2.mean(0)))
for j in [1,2,4,5,8]:
    d=D[j][1]
    t=d@np.linalg.pinv(A[1])
    e=d-t@A[1]
    print("\nUPDATE",j,"left-transform residual",np.linalg.norm(e),
          "original norm",np.linalg.norm(d))
    if j==1:
        print("left transform",t)
        print("residual singular values",np.linalg.svd(e,compute_uv=False))
        u,s,vh=np.linalg.svd(d,full_matrices=False)
        print("right singular alignments with constant weight direction",vh[:6,:128].sum(1)/np.sqrt(128))
        print("left singular vectors",u[:,:5])
for j,k in [(4,7),(2,9)]:
    r,s=R[j][1],R[k][1]
    dist=np.linalg.norm(r[:,None,:]-s[None,:,:],axis=2)
    print("\nROW MATCH",j,k,"nearest original rows",dist.argmin(0),"distances",dist.min(0))
    t=s@np.linalg.pinv(r)
    print("row-transform",t,"resid",np.linalg.norm(s-t@r))
