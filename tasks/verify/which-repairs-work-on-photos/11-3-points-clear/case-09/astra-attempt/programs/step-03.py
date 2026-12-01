# WHY: Identify algebraic relationships between repaired weight matrices; least squares is only between weight tensors.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
R=B[None]+D2
print("Edit strength ratios and residuals")
for i,j in [(0,6),(7,8),(5,2),(0,3)]:
    for nm,D in [("fc1",D1),("fc2",D2),("fc2 w",D2[:,:,:-1])]:
        t=np.sum(D[i]*D[j])/np.sum(D[i]*D[i])
        print(i,j,nm,"ratio",t,"relative residual",np.linalg.norm(D[j]-t*D[i])/np.linalg.norm(D[j]))
print("\nRow-space fits between complete repaired fc2 weights")
for i,j in [(0,3),(7,0),(0,6),(5,2),(7,4),(1,9)]:
    T=R[j]@np.linalg.pinv(R[i])
    res=np.linalg.norm(R[j]-T@R[i])/np.linalg.norm(R[j])
    print(i,"->",j,"residual",res)
    if res<0.04:
        print(T)
print("\nCand0->3 row nearest matches (weight-only / augmented)")
for j in range(12):
    dis=np.linalg.norm(R[0]-R[3,j],axis=1)
    print(j,[(int(i),round(float(dis[i]),5)) for i in np.argsort(dis)[:3]])
print("\nSource and repaired output-weight means over hidden-unit coordinates")
for j,Q in [(-1,B)]+[(j,R[j]) for j in range(10)]:
    print(j,np.mean(Q[:,:-1],axis=1))
print("\nFirst-layer edit/source inner products")
for j in range(10):
    print(j,"D1/source", np.sum(A*D1[j]),"D2/source",np.sum(B*D2[j]),
          "source and edited fc1 row-mean range", 
          np.percentile((A+D1[j])[:,:-1].mean(axis=1),[0,25,50,75,100]))
