# WHY: Examine the geometry of a potential partial class-axis balance, using only head paths and frozen weights.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=165)
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
inv=-.022*(diag['ui']*sc[:,None]).T@(diag['vp']-1)
qa=A-.62*diag['dc'][:,None]+inv
ff=ren(F);uc,sf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
z=J@l@qa; z-=z.mean(1,keepdims=True)
# within the frozen-weight semantic subspace, derive a relative row-strength metric
for d in [12,20]:
 X=(z@uc[:,:d])/(sf[:d]**1.6+.85**1.6)
 G=X@X.T; G/=np.trace(G)/11
 print("evals",np.linalg.eigvalsh(G))
 t=J@psym(G+.20*J,-.25,.16)@J
 t*=11/np.trace(t)
 print('map, centered on identity',t-J)
