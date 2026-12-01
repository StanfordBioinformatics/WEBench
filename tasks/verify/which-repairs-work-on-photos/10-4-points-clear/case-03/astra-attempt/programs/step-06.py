# WHY: Recover exact groupwise scaling, row mixing, and bias changes by comparing weight tensors.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Candidate 6 vs 3 output update rowwise scale and bias residual")
for k in range(12):
    x=D2[3,k,:-1];y=D2[6,k,:-1]
    a=np.dot(x,y)/np.dot(x,x)
    print(k,a,"weight residual",np.linalg.norm(y-a*x),"bias residual",D2[6,k,-1]-a*D2[3,k,-1])
print("Candidate 9 vs 0 output update rowwise scale and bias residual")
for k in range(12):
    x=D2[0,k,:-1];y=D2[9,k,:-1]
    a=np.dot(x,y)/np.dot(x,x)
    print(k,a,"weight residual",np.linalg.norm(y-a*x),"bias residual",D2[9,k,-1]-a*D2[0,k,-1])
print("Candidate 9 decomposition into original head and candidate 0 rows")
X=np.vstack([A2,B2[0]])
T=np.linalg.lstsq(X.T,B2[9].T,rcond=None)[0].T
print("residual",np.linalg.norm(B2[9]-T@X))
print(T)
print("Candidate first-layer row statistics")
for j in [-1]+list(range(10)):
    X=A1 if j==-1 else B1[j]
    print(j,"row mean quantiles",np.quantile(X[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]),
          "positive fraction",np.mean(X[:,:128]>0),
          "all-negative rows",np.sum(np.all(X<=0,axis=1)))
print("Candidate output row means")
for j in range(10):
    print(j,B2[j,:,:128].mean(1))
