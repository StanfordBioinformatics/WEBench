# WHY: Compare within-group readout coefficients in the upper tail of each weight-derived hidden direction.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
qa=A-.62*diag['dc'][:,None]-.022*(diag['ui']*sc[:,None]).T@(diag['vp']-1)
Y,H=geom(qa,l)
for key in [[3,2,8,10],[6,5,9,11],[0,1,4,7]]:
 print("rows: output weights, columns: high-direction subsets",key)
 for quant in [.6,.85]:
  print(np.stack([l[key][:,H[c]>np.quantile(H[c],quant)].mean(1) for c in key],axis=1))
