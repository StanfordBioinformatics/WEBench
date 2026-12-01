# WHY: Study nonnegative weight-derived common modes and analytic projection corrections, without evaluating any network input.
import numpy as np
D=np.load("/work/weight_analysis.npz")
F,b,A,c,y=(D[k] for k in ["F","b","A","c","y"])
F=F-F.mean(axis=0); b=b-b.mean()
G=F@F.T
q=np.diag(G).copy();q-=q.mean()
r=A.sum(axis=1)
baselines={
    "uniform":np.ones(128),
    "incoming-norm":np.linalg.norm(A,axis=1),
    "negative-extreme":-F.min(axis=0),
    "outgoing-norm":np.linalg.norm(F,axis=0),
    "negative-rms":np.sqrt(np.mean(np.minimum(F,0)**2,axis=0)),
}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Common-mode weight geometry:")
for name,m in baselines.items():
    fm=F@m
    print(name, "corr with norm^2",np.corrcoef(fm,q)[0,1],
          "corr with incoming row sums",np.corrcoef(m,r)[0,1] if np.std(m)>0 else None,
          "relative spread",np.std(m)/np.mean(m),
          "F-direction norm",np.linalg.norm(fm)/np.linalg.norm(m))
a=np.linalg.solve(G+.5*np.eye(20),y)
d=a@F
print("Unprojected contrast norm:",np.linalg.norm(d))
for name,m in baselines.items():
    dp=d-m*(d@m)/(m@m)
    print(name,"cos to unprojected",dp@d/(np.linalg.norm(dp)*np.linalg.norm(d)),
          "uniform response",dp.sum()/np.linalg.norm(dp),
          "bias",a@b/np.linalg.norm(dp),
          "coefficient-change norm",np.linalg.norm(dp-d)/np.linalg.norm(d))
    print(" signed weight alignments:",y*(F@dp)/(np.linalg.norm(F,axis=1)*np.linalg.norm(dp)))
    print(" 20 row-norm offsets:",(F@(dp-d))/np.linalg.norm(dp))
print("Weight-derived center directions:")
for name,m0 in [("uniform",np.ones(128)*np.mean(-F.min(axis=0))),("negative-extreme",-F.min(axis=0))]:
    # Circumcenter correction: equalizes ||F_i+m||^2, using only row-weight geometry.
    m=m0+F.T@np.linalg.pinv(G)@(-.5*q-F@m0)
    print(name, "min/max",m.min(),m.max(),
          "cos to uniform",m.sum()/np.sqrt(128)/np.linalg.norm(m),
          "cos to negative extreme",m@baselines["negative-extreme"]/np.linalg.norm(m)/np.linalg.norm(baselines["negative-extreme"]),
          "circumcenter residual",np.linalg.norm(F@m+.5*q))
    dp=d-m*(d@m)/(m@m)
    print(" contrast cosine",dp@d/np.linalg.norm(dp)/np.linalg.norm(d),
          "uniform response",dp.sum()/np.linalg.norm(dp))
    print(" signed alignments:",y*(F@dp)/(np.linalg.norm(F,axis=1)*np.linalg.norm(dp)))
