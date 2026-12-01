# WHY: Identify exact algebraic repair mechanisms and row mixing by comparing supplied weight matrices.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cos(a,b):
    return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print("A norm, mean-column component, bias",np.linalg.norm(A),np.linalg.norm(A[:,:-1].mean(axis=1)*np.sqrt(128)),np.linalg.norm(A[:,-1]))
ua,sa,va=np.linalg.svd(A,full_matrices=False)
print("A sv",sa[:15])
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    av=A@v[0]
    scale=np.dot(u[:,0]*s[0],av)/np.dot(av,av)
    print(j, "rank1 U vs A*v cos",cos(u[:,0],av),"scale",scale,
          "vs A rowmean",cos(u[:,0],A[:,:-1].mean(axis=1)),
          "v vs uniform",v[0,:-1].sum()/np.sqrt(128),
          "v vs A top",cos(v[0],va[0]))
    print(" U vs other edit topU",[(k,round(cos(u[:,0],np.linalg.svd(D1[k],full_matrices=False)[0][:,0]),4)) for k in [4,6,7]])
    print(" fc1 row sums mean/std", (A+D1[j])[:,:-1].sum(1).mean(),(A+D1[j])[:,:-1].sum(1).std())
# Pairwise linear relations among edit tensors, including original matrix.
for x,y in [(0,2),(0,9),(1,4),(3,4),(5,7),(6,8)]:
    for name,Ds,base in [("D1",D1,A),("D2",D2,B)]:
        X=np.column_stack((Ds[y].ravel(),base.ravel()))
        coef=np.linalg.lstsq(X,Ds[x].ravel(),rcond=None)[0]
        res=np.linalg.norm(X@coef-Ds[x].ravel())
        print(x,y,name,"edit/base coefficients",coef,"residual",res)
# Nearest row assignment and least-squares mixing of complete fc2 weight matrices.
for x,y in [(1,4),(0,9),(3,4),(5,7),(0,2)]:
    bx=B+D2[x]; by=B+D2[y]
    mix=bx@np.linalg.pinv(by)
    print("row mixing",x,"from",y,"\n",mix)
    print("mixing residual",np.linalg.norm(bx-mix@by))
# Are rank-one edits centered source row means?
for j in [6,8]:
    C=A[:,:-1].mean(axis=1)[:,None]*np.ones((1,128))
    k=np.vdot(D1[j,:,:-1],C)/np.vdot(C,C)
    print("center",j,k,"residual",np.linalg.norm(D1[j,:,:-1]-k*C))
