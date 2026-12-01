# WHY: Measure role-dependent readout offsets conditionally on weight-based unit prominence indicators.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
qa=A-.62*diag['dc'][:,None]-.022*(diag['ui']*sc[:,None]).T@(diag['vp']-1)
ff=ren(F); uc,scf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
for v in [qa.mean(1),np.linalg.norm(qa@uc[:,:9],axis=1),qa@W['attn_q']]:
 print('means by quintiles')
 for k in np.array_split(np.argsort(v),5):
  print(l[:,k].mean(1))
