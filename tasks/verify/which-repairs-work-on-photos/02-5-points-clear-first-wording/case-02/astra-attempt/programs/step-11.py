# WHY: Test algebraic low-rank perturbation hypotheses by minimizing residual singular-value tails between weight matrices.
import numpy as np
from scipy.optimize import minimize_scalar
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference.npz"); Ah,Bh=r["Ah"],r["Bh"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for layer,D in [(1,D1),(2,D2)]:
    for i,j in [(5,0),(5,4),(1,0),(7,8)]:
        for rank in [1,2,3]:
            def fun(t):
                s=np.linalg.svd(D[i]-t*D[j],compute_uv=False)
                return np.sum(s[rank:]**2)
            opt=minimize_scalar(fun,bounds=(-1,3),method="bounded",options={"xatol":1e-10})
            s=np.linalg.svd(D[i]-opt.x*D[j],compute_uv=False)
            print(layer,i,j,"rank",rank,"scale",opt.x,"tail norm",np.sqrt(opt.fun),"leading residual s",s[:6])
for D in [D1,D2]:
    for target in [5,7]:
        basis=[D[j].ravel() for j in [0,1,6,8]]
        co=np.linalg.lstsq(np.array(basis).T,D[target].ravel(),rcond=None)[0]
        residual=D[target]-sum(co[k]*D[j] for k,j in enumerate([0,1,6,8]))
        print("multi edit fit",D.shape,target,co,"rel residual",np.linalg.norm(residual)/np.linalg.norm(D[target]))
print("A2-reference row sum differences on special rows")
for k in [4,14,16,34,39,50,53,60,61,90,96,107,119]:
    X=A+D1[2]
    print(k,X[k,:128].sum(),Ah[k,:128].sum(),np.linalg.norm(X[k]-Ah[k]))
