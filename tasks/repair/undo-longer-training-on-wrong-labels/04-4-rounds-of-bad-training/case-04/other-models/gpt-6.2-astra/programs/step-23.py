# WHY: Measure scale and residual specificity of candidate recipient rows independently of shared donor components.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
exec(open('/work/design.py').read())
y,h=geom(A+da,l); oy,oh=geom(A,B)
for key in [[3,2,8,10],[6,5,9,11]]:
 r,*ds=key
 for c in key:
  k=np.argsort(h[c])[-25:]
  print(c,'mean B before, B proposed, shift, old H, Amean, edited Amean on top H',np.mean(B[c,k]),np.mean(l[c,k]),np.mean(l[c,k]-B[c,k]),np.mean(oh[c,k]),np.mean(A[k]),np.mean((A+da)[k]))
 print("recipient new q values",np.quantile(l[r],[.02,.1,.3,.5,.7,.85,.93,.98]),"cos(H vs B)",(std(l[r],0)*h[r]).mean())
 print("joint regression of recipient path onto donor paths")
 for qb,qa in [(B,A),(l,A),(l,A+da)]:
  z=std(J@qb@qa); X=z[ds].T; yy=z[r]
  co=np.linalg.lstsq(X,yy,rcond=None)[0]; print(co,np.mean((yy-X@co)**2))
