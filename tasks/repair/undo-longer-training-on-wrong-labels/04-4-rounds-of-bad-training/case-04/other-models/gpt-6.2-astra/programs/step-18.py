# WHY: Inspect weight signatures of units at the extremes of the fc1 row-offset distribution.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
exec(open('/work/geom.py').read())
Y,H=geom(A,B)
i=np.argsort(A.mean(1))
print('row#, mean,sd, donor max, unaffected max, recipient max, actual output weights')
print(np.c_[i[:30],100*A.mean(1)[i[:30]],100*A.std(1)[i[:30]],100*B[:,i[:30]].T])
print("highest")
print(np.c_[i[-10:],100*A.mean(1)[i[-10:]],100*A.std(1)[i[-10:]],100*B[:,i[-10:]].T])
