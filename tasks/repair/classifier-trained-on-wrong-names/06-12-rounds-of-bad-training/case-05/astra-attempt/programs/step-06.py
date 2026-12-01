# WHY: Compare two explicitly defined low-rank, weight-only corrections and their algebraic sizes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]);B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.array([0,1,2,5,6,7,8,9,11]);T=np.array([3,4,10])
q=B[D].mean(0); q/=np.linalg.norm(q)
C=B-np.outer(B@q,q)
H=C[:,:128]-C[:,:128].mean(0)
Hs=H-H.mean(1)[:,None]
u,s,v=np.linalg.svd(A,full_matrices=False)
j=np.argmax(np.abs(v[:,:128].sum(1)))
p=v[j]
x=A@p
min_u=np.linalg.pinv(Hs,rcond=1e-9)@(H@x)
svd_u=x-x.mean()
print("direction norm and average",np.linalg.norm(p),p[:128].mean(),p[-1])
print("singular values centered fc2 feature contrasts",np.linalg.svd(Hs,compute_uv=False))
print("minimal U norm/mean",np.linalg.norm(min_u),min_u.mean())
print("SVD-centered U norm/mean",np.linalg.norm(svd_u),svd_u.mean())
print("U cosine",min_u@svd_u/np.linalg.norm(min_u)/np.linalg.norm(svd_u))
print("min-U condition residual",np.linalg.norm(H@(x-min_u)))
print("svd-U condition residual",np.linalg.norm(H@(x-svd_u)))
for name,z in [("singular",svd_u),("minimum",min_u)]:
    for beta in [.7,1.]:
        Ap=A-beta*np.outer(z,p)
        print("\n",name,beta)
        print("A edit norm",np.linalg.norm(Ap-A))
        print("row sums",np.quantile(Ap[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]))
        print("A bias quantiles",np.quantile(Ap[:,-1],[0,.1,.5,.9,1]))
        E=H@Ap
        print("effective norm",np.linalg.norm(E,axis=1))
        print("effective uniform coefficients",E[:,:128].sum(1))
        print("effective singular",np.linalg.svd(E,compute_uv=False))
        print("status effective norm",np.linalg.norm(E[T].mean(0)-E[D].mean(0)))
# Compare target group covariance with the other three members after the fc2 projection.
for g,t in [([0,1,11],3),([2,6,8],10),([5,7,9],4)]:
    R=C[g]; gm=R@R.T
    print("group",g,t,"D offdiag mean",(gm.sum()-np.trace(gm))/6,
          "target-D mean",(C[t]@R.T).mean())
