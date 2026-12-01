# WHY: Quantify shared suppressive structure using only classifier weights.
import numpy as np
z=np.load("/work/source_weights.npz")
B=z["fc2_w"]; A=z["fc1_w"]
T=np.array([1,4,6]); R=np.array([0,2,3,5,7,8,9,10,11])
Bc=B-B.mean(1,keepdims=True)
t=Bc[T].mean(0); r=Bc[R].mean(0); c=Bc.mean(0); d=t-r
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("targetavg, removedavg, allavg, contrast cov")
print(np.cov(np.array([t,r,c,d]),bias=True))
print("corr common/contrast",np.corrcoef(c,d)[0,1],"contrast-on-common slope",d@c/(c@c))
print("centered common quantiles",np.quantile(c,[0,.01,.025,.05,.1,.25,.5,.75,.9,.95,.975,.99,1]))
print("column group summaries: idx Amean Astd targetavg removedavg common")
ix=np.argsort(c)
print(np.column_stack((ix[:20],A.mean(1)[ix[:20]],A.std(1)[ix[:20]],t[ix[:20]],r[ix[:20]],c[ix[:20]])))
for subset in [np.arange(128),np.where(c>-.10)[0],np.where(c>-.05)[0]]:
    print("subset",len(subset))
    print("common std",c[subset].std(),"median-based scale",1.4826*np.median(abs(c[subset]-np.median(c[subset]))))
    print("cov",np.cov(np.array([t[subset],r[subset],c[subset],d[subset]]),bias=True))
# These are candidate transformations defined from tensor structure, not optimized on behavior.
for k in [0, .5, .75, 1]:
    Bnew=Bc.copy()
    Bnew[R]-=(4/3)*k*c
    cov=np.cov(Bnew,bias=True)
    off=cov[np.ix_(R,R)]
    off=off[~np.eye(len(R),dtype=bool)]
    print("common-removal fraction",k,"row std",Bnew.std(1),"mean removed off-diagonal covariance",off.mean())
print("initial uniform weight variance",1/(3*128),"variance of 12-row mean at initialization",1/(3*128*12))
