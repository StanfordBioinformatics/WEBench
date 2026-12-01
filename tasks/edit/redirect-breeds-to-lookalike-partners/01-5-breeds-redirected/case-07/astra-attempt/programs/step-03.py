# WHY: Measure relationships among weight tensors to assess common-mode calibration, without evaluating the network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
w=np.asarray(W["fc2_w"])
v=w-w.mean(axis=0)
a=np.asarray(W["fc1_w"])
b=np.asarray(W["fc2_b"])
n2=np.sum(v*v,axis=1)
directions={
    "ones":np.ones(128),
    "fc1 row norm":np.linalg.norm(a,axis=1),
    "fc1 row energy":np.sum(a*a,axis=1),
    "fc1 row sum":a.sum(axis=1),
    "fc2 coordinate RMS":np.sqrt(np.mean(v*v,axis=0)),
}
print("unit  centered norm^2  centered row sum  bias")
print(np.column_stack([np.arange(20),n2,v.sum(axis=1),b]))
for name,d in directions.items():
    d=d/np.linalg.norm(d)
    p=v@d
    perp=v-np.outer(p,d)
    nperp=np.sum(perp*perp,axis=1)
    q=nperp-nperp.mean()
    slope=(q@p)/(q@q)
    print(name,"corr(norm^2, component)",np.corrcoef(n2,p)[0,1],
          "corr(perpendicular norm^2, component)",np.corrcoef(nperp,p)[0,1],
          "weight-statistic slope",slope,
          "component range",p.min(),p.max())
print("row-norm squared vs fc2 bias correlation:",np.corrcoef(n2,b)[0,1])
