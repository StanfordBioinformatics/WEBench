# WHY: Examine relationships among final-layer weight moments and incoming-weight alignments, using weights only.
import numpy as np,itertools
from scipy.stats import skew,kurtosis
z=np.load("/work/weights_copy.npz")
U=z["fc1_w"]; V=z["fc2_w"]
mu=V.mean(1); var=V.var(1)
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("class mean variance skew kurtosis")
for j in range(12): print(j,mu[j],var[j],skew(V[j]),kurtosis(V[j]))
for excluded in [[],groups[0],groups[1],groups[2]]:
    idx=[j for j in range(12) if j not in excluded]
    X=np.column_stack([np.ones(12),var])
    c=np.linalg.lstsq(X[idx],mu[idx],rcond=None)[0]
    print("Exclude",excluded,"mean-vs-variance coefficients",c,"residuals",mu-X@c)
print("Within-group mean/variance contrasts")
for G in groups:
    for j in G:
        others=[k for k in G if k!=j]
        print(j,"mean contrast",mu[j]-mu[others].mean(),"variance contrast",var[j]-var[others].mean())
s=U.mean(1)
contrasts=np.array([4*V[j]-V[G].sum(0) for G in groups for j in G])
B=4*V[7]-V[groups[1]].sum(0)
X=np.column_stack([np.ones(128),B])
res=s-X@np.linalg.lstsq(X,s,rcond=None)[0]
print("Residual incoming-mean correlations after removing B->7 direction")
for G in groups:
    print([(j,float(np.corrcoef(res,4*V[j]-V[G].sum(0))[0,1])) for j in G])
print("Incoming rowmean std",s.std(),"after B contrast",res.std())
print("Linear versus sign-alignment to fixed candidate weight contrasts")
for opts in [(-1,7,-1),(6,7,-1),(-1,7,5),(-1,7,11),(6,7,5),(6,7,11)]:
    d=sum((4*V[t]-V[G].sum(0) for G,t in zip(groups,opts) if t>=0),start=np.zeros(128))
    print(opts,"linear",np.corrcoef(s,d)[0,1],"sign",np.corrcoef(s,np.sign(d))[0,1],
          "positive/negative incoming means",s[d>0].mean(),s[d<0].mean())
