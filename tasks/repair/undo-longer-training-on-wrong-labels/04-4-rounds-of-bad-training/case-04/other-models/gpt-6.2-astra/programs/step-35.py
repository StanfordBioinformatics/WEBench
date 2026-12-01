# WHY: Check the strength and independence of recipient hidden weight directions in the revised repair.
import numpy as np
np.set_printoptions(precision=3,linewidth=160,suppress=True)
exec(open('/work/design2.py').read())
sc=np.array([.64,.41,.77,.70,.82,.70])
qa=A-.62*diag['dc'][:,None]-.022*(diag['ui']*sc[:,None]).T@(diag['vp']-1)
Y,H=geom(qa,l)
for key in [[3,2,8,10],[6,5,9,11]]:
 print("class order",key,"H cosines")
 print(np.corrcoef(H[key]))
 print("B vs H cosines")
 print(std(l[key])@H[key].T/128)
