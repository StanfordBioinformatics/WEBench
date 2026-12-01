# WHY: Measure shared suppression and surviving class contrasts from weight products,
# decompositions, and correlations only; no network inputs or activations are computed.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
dead=np.array([0,2,3,4,5,8,9,10,11]); live=np.array([1,7,6])
m=B[dead].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
print("Suppression mean norm/range",np.linalg.norm(m),m.min(),m.max())
print("Projection on common obsolete-row direction", B@m/(m@m))
print("Common direction correlations:")
for name,x in [("A row means",A.mean(1)),("A row norms",np.linalg.norm(A,axis=1)),("A bias",a),
               ("B live mean",B[live].mean(0)),("B live abs mean",np.abs(B[live]).mean(0))]:
    print(name,corr(m,x))
print("fc2 rows: idx, norm, mean, min,max,positive-count, projected-resid-norm")
for i in range(12):
    r=B[i]-(B[i]@m)/(m@m)*m
    print(i,np.linalg.norm(B[i]), B[i].mean(),B[i].min(),B[i].max(),(B[i]>0).sum(), np.linalg.norm(r))
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
print("Fc1 top12 singular correlations with suppression",u[:,:12].T@m/np.linalg.norm(m))
print("A.T @ common norm",np.linalg.norm(A.T@m))
print("A col mean norm",np.linalg.norm(A.mean(0)))
print("A row means quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
P=np.eye(12)
for g in groups: P[np.ix_(g,g)]-=np.ones((4,4))/4
C=P@B
print("group contrast fc2 norms",np.linalg.norm(C,axis=1))
print("group contrast vs suppression",C@m/np.linalg.norm(m))
print("group contrast singular",np.linalg.svd(C,compute_uv=False))
print("group contrast A product norms", np.linalg.norm(C@A,axis=1))
print("B@A norms",np.linalg.norm(B@A,axis=1))
print("A singular alignment with B", np.linalg.norm(B@u[:,:12],axis=0))
print("A singular alignment with group contrasts",np.linalg.norm(C@u[:,:12],axis=0))
print("A singular alignment with receivers",np.linalg.norm(B[live]@u[:,:12],axis=0))
print("head column table: idx, common, Arowmean, Arownorm, bias, three live weights")
for j in np.argsort(m):
    print(j,round(m[j],4),round(A[j].mean(),4),round(np.linalg.norm(A[j]),4),round(a[j],4),
          np.round(B[live,j],4))
