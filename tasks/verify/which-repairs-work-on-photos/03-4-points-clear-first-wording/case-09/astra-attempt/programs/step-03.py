# WHY: Identify exact scaling, row transformations, and source-direction removal in the supplied weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
for name,D in [("D1",D1),("D2 weights",D2[:,:,:-1])]:
    print("\n",name)
    for j,k in [(1,3),(2,8),(2,9),(4,7),(5,6),(4,9),(0,4),(0,9)]:
        a=D[j]; b=D[k]
        t=np.sum(a*b)/np.sum(a*a)
        R=b-t*a
        print(j,"->",k,"scale",t,"residual",np.linalg.norm(R),"singulars",np.linalg.svd(R,compute_uv=False)[:6])
print("\nSource fc1 row means; edit changes relative to these")
r=A[:,:128].mean(axis=1)
for j in range(10):
    d=D1[j,:,:128].mean(axis=1)
    print(j,"mean src/edit/final norm",np.linalg.norm(r),np.linalg.norm(d),np.linalg.norm(r+d),"scale",np.dot(d,r)/np.dot(r,r),"cos",np.dot(d,r)/(np.linalg.norm(r)*np.linalg.norm(d)))
print("Source fc2 row means",B[:,:128].mean(axis=1))
for j in range(10):
    print(j,"fc2 row means",(B+D2[j])[:,:128].mean(axis=1))
    if j in [1,3]:
        u,s,v=np.linalg.svd(D2[j],full_matrices=False)
        print("D2 direction 0",v[0,:20],"bias",v[0,-1])
        print("D2 direction 1",v[1,:20],"bias",v[1,-1])
for j in range(10):
    H=A+D1[j]
    E=B+D2[j]
    print(j,"fc1 svals",np.linalg.svd(H,compute_uv=False)[:8],
          "fc2 svals",np.linalg.svd(E,compute_uv=False)[:8])
print("\nClass row transformation candidate2 -> candidate8")
X=B+D2[2]; Y=B+D2[8]
for i in range(12):
    diffs=np.linalg.norm(Y[i,None,:]-X,axis=1)
    cos=(X@Y[i])/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y[i]))
    print(i,"closest",np.argmin(diffs),np.min(diffs),"cos closest",np.argmax(cos),np.max(cos),
          "delta scale",np.dot(D2[8,i],D2[2,i])/np.dot(D2[2,i],D2[2,i]))
