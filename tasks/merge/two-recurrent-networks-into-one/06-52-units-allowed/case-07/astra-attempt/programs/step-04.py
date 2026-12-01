# WHY: Compute reachability and observability decompositions entirely from weight-derived matrices.
import numpy as np
import scipy.linalg as la
D=np.load("/work/linear_parts.npz")
F=la.block_diag(D["A_F"],D["B_F"])
G=np.vstack([D["A_G"],D["B_G"]])
d=np.r_[D["A_d"],D["B_d"]]
C=la.block_diag(D["A_C"],D["B_C"])
B=np.column_stack([G,d])
for name,f,b,c in [
    ("A",D["A_F"],np.column_stack([D["A_G"],D["A_d"]]),D["A_C"]),
    ("B",D["B_F"],np.column_stack([D["B_G"],D["B_d"]]),D["B_C"]),
    ("joint",F,B,C)]:
    # Each column below is a weight-derived direction, not a specific input trajectory.
    powers=[]
    q=b.copy()
    for k in range(128):
        powers.append(q)
        q=f@q
    reach=np.concatenate(powers,axis=1)
    U,s,_=la.svd(reach,full_matrices=False)
    print(name,"reachability singular values",s)
    P=la.solve_discrete_lyapunov(f,b@b.T)
    Q=la.solve_discrete_lyapunov(f.T,c.T@c)
    e,L=la.eigh(P)
    root=L*np.sqrt(np.maximum(e,0))
    hsv=np.sqrt(np.maximum(la.eigvalsh(root.T@Q@root),0))[::-1]
    print(name,"Hankel singular values",hsv)
    if name=="joint":
        for k in [16,18,20,21,22,23,24,26,30]:
            u=U[:,:k]
            print("rank",k,"input residual",la.norm(B-u@(u.T@B)),
                  "invariance residual",la.norm(F@u-u@(u.T@F@u)))
        np.savez("/work/joint_linear.npz",F=F,G=G,d=d,C=C,U=U,s=s,P=P,Q=Q)
