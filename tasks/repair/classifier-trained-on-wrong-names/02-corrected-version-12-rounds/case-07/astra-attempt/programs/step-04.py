# WHY: Compare weight-space projections and measure coarse-group versus within-group structure.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.array([0,2,3,4,5,6,7,9,10]); T=np.array([1,8,11])
groups=[[0,1,5,6],[4,7,8,10],[2,3,9,11]]
v=B[T].mean(0)-B[D].mean(0)
Bc=B-B.mean(0)
L,s,R=np.linalg.svd(Bc,full_matrices=False)
u=v/np.linalg.norm(v)
print("centered B singular values",s)
print("status alignment with B right singular vectors",R@u)
print("fc1 v projection norm",np.linalg.norm(v@A), "norm v",np.linalg.norm(v))
U,sa,Va=np.linalg.svd(A,full_matrices=False)
print("status alignment with first 20 A left singular vectors",U[:,:20].T@u)
print("A image of status mean and norm",(u@A).mean(),np.linalg.norm(u@A))
print("fc1 rowmean and status cosine",u@(A.mean(1)/np.linalg.norm(A.mean(1))))
c=np.ones(12)/9; c[T]=-1/3
C=Bc-np.outer(c,c@Bc)/(c@c)
Pr=Bc-np.outer(Bc@u,u)
Svd=Bc-s[0]*np.outer(L[:,0],R[0])
for name,F in [("balanced",C),("status-right",Pr),("svd-one",Svd)]:
 print("\n",name, "row norms",np.linalg.norm(F,axis=1))
 print("row sums",F.sum(1))
 for g,j in zip(groups,T):
  k=[i for i in g if i!=j]; m=F[k].mean(0); z=F[j]
  print(g,"target/dropped mean projection", z@m/(m@m), "target residual norm",np.linalg.norm(z-(z@m/(m@m))*m))
  ma=m@A; za=z@A
  print("  BA target/dropped projection",za@ma/(ma@ma),"BA residual norm",np.linalg.norm(za-(za@ma/(ma@ma))*ma))
P=np.zeros((12,12))
for g in groups:
 P[np.ix_(g,g)]=1/4
H=np.eye(12)-P
G=P-np.ones((12,12))/12
for name,F in [("source",Bc),("balanced",C),("status-right",Pr),("svd-one",Svd)]:
 print(name,"between/within B norm",np.linalg.norm(G@F),np.linalg.norm(H@F),
       "between/within BA norm",np.linalg.norm(G@F@A),np.linalg.norm(H@F@A))
 print("within B spectrum",np.linalg.svd(H@F,compute_uv=False)[:9])
 print("within BA spectrum",np.linalg.svd(H@F@A,compute_uv=False)[:9])
np.savez("/work/head_geometry.npz",balanced=C,status_right=Pr,svd_one=Svd,status=u,groups=P)
