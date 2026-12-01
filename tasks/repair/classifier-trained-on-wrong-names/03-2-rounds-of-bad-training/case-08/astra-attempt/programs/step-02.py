# WHY: Measure weight-only correlations and group geometry to distinguish shared label-collapse shifts from class-specific structure.
import numpy as np
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
sinks=[7,2,9]; donors=[0,1,3,4,5,6,8,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
am=A.mean(1)
contrast=B[sinks].mean(0)-B[donors].mean(0)
colmean=B.mean(0)
G=np.array([B[g[-1]]-B[g[:-1]].mean(0) for g in groups])
items=np.array([am,a,np.linalg.norm(A,axis=1),colmean,contrast,*G])
print("correlation rows: Amean, Abias, Anorm, Bcolmean, mean contrast, group contrasts")
print(np.corrcoef(items))
print("group means pairwise distances")
print(np.array([B[g].mean(0) for g in groups])@np.array([B[g].mean(0) for g in groups]).T)
for g in groups:
    x=B[g]
    print("group",g)
    print("row percentiles",np.percentile(x,[0,10,25,50,75,90,100],axis=1).T)
    print("centered gram",(x-x.mean(0))@(x-x.mean(0)).T)
print("stratify hidden units by Amean")
for lo,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.02),(.02,1)]:
    mask=(am>=lo)&(am<hi)
    print(lo,hi,mask.sum(),"output class means",B[:,mask].mean(1),"bias mean",a[mask].mean())
print("neuron table: index Amean Abias Anorm Bmean Bcontrast B-group-contrasts")
print(np.c_[np.arange(128),am,a,np.linalg.norm(A,axis=1),colmean,contrast,G.T])
print("effective product row norms",np.linalg.norm(B@A,axis=1))
print("effective product mean", (B@A).mean(1))
print("A alignment contrast regression coefficients")
print(np.linalg.lstsq(G.T,A,rcond=None)[0].mean(1))
print("A singular left projections on contrast")
u,s,v=np.linalg.svd(A,full_matrices=False)
print("s",s[:15])
print("left contrast projections",G@u[:,:15])
print("right mean",v[:15].mean(1))
