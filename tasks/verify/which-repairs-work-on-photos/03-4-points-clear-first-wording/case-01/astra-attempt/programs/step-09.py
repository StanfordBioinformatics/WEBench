# WHY: Test column-rescaling and inactive-unit signatures in candidate weight edits to distinguish parameter gauges from substantive changes.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=180)
z=np.load("/work/heads.npz");r=np.load("/work/reference.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
H1,H2,R2,N2=[r[k] for k in ("H1","H2","R2","N2")]
T=A2+D2[3]/1.6
colscale=np.sum(T*H2,axis=0)/np.sum(H2*H2,axis=0)
res=T-H2*colscale
print("column scale residual",np.linalg.norm(res)/np.linalg.norm(T))
print("column scales",colscale)
print("column residual relative quantiles",
      np.quantile(np.linalg.norm(res,axis=0)/np.linalg.norm(T,axis=0),[0,.1,.25,.5,.75,.9,1]))
dead=[2,12,64,70,76]
for i in dead:
    print("UNIT",i,
          "source/H2/T column norm",np.linalg.norm(A2[:,i]),np.linalg.norm(H2[:,i]),np.linalg.norm(T[:,i]),
          "D1[0] row norm",np.linalg.norm(D1[0,i]),
          "D1[1] row norm",np.linalg.norm(D1[1,i]))
    print("H2",H2[:,i])
    print("T-H2",N2[:,i])
idx=np.unravel_index(np.argsort(np.abs(N2).ravel())[-20:],N2.shape)
for a,b in zip(*idx):
    print("large residual",a,b,"resid",N2[a,b],"H2",H2[a,b],"source",A2[a,b],"ratio",T[a,b]/H2[a,b])
print("row error cross-correlation:\n",N2@N2.T)
