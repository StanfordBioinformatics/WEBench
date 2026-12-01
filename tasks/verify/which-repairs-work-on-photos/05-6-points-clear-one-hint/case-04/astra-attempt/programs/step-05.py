# WHY: Compare repair strength along shared weight directions, separating class-invariant output shifts.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
m1=D1[:,:,:-1].mean(2)
m2=D2[:,:,:-1].mean(2)
m2c=m2-m2.mean(1,keepdims=True)
groups=[[0,1,5,4],[2,7,9,11],[3,8,10,6]]
Q=np.zeros((3,12))
for k,g in enumerate(groups):
    Q[k,g[:3]]=-1/3
    Q[k,g[-1]]=1
print("Coefficients relative to candidate3's direction; orthogonal residual norms")
for j in range(10):
    out=[]
    for M in [m1,m2c,m2@Q.T]:
        ref=M[3]; cur=M[j]
        t=cur@ref/(ref@ref)
        out.extend([t,np.linalg.norm(cur-t*ref)])
    print(j,np.array(out))
print("fc1 row-mean correlations with outgoing class contrasts")
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    am=a[:,:-1].mean(1)
    C=Q@b[:,:-1]
    print(j,"positive/negative row-mean norm",
          np.linalg.norm(am[am>0]),np.linalg.norm(am[am<0]),
          "mean/contrast cosines",C@am/(np.linalg.norm(C,axis=1)*np.linalg.norm(am)))
# Separate the two layers' contributions to the composed-weight group means.
print("Composed-weight group-mean terms: source, first-layer edit, second-layer edit, interaction")
base=Q@B[:,:-1]@A[:,:-1].mean(1)
for j in range(10):
    t1=Q@B[:,:-1]@m1[j]
    t2=Q@D2[j,:,:-1]@A[:,:-1].mean(1)
    t12=Q@D2[j,:,:-1]@m1[j]
    print(j,np.column_stack([base,t1,t2,t12,base+t1+t2+t12]))
print("fc1 edit right-singular-direction summaries")
for j in [0,3,5,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:-1].mean()<0:
        v[0]*=-1;u[:,0]*=-1
    print(j,"SV",s[0],"right quantiles",np.quantile(v[0,:-1],[0,.1,.5,.9,1]),
          "bias coordinate",v[0,-1],"negative entries",np.sum(v[0,:-1]<0))
