# WHY: Estimate classwise magnitude ranges for an inverse orphan-row shift using output-weight quantiles by role.
import numpy as np
np.set_printoptions(precision=4,linewidth=180,suppress=True)
exec(open('/work/geom.py').read())
p=np.array([.015,.06,.15,.3,.5,.7,.85,.93,.975])
q=np.quantile(B,p,axis=1).T
print("mean and quartiles over unaffected")
print(q[N]); print(q[N].mean(0))
print("unaffected minus donor")
print(q[N].mean(0)-q[D])
print("unaffected minus recipient")
print(q[N].mean(0)-q[[3,6]])
print("means of inactive estimates using three shifts at middle/high")
for m in [.03,.04,.05]:
 y=B[D]+m+.3*np.maximum(-.04-B[D],0)
 print(m,y.mean(1), y.std(1),np.quantile(y,.90,axis=1))
