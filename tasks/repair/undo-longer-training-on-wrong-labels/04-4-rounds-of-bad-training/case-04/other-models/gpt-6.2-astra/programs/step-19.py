# WHY: Measure a learned-structure indicator for fc1 units against their weight ranges and row centers.
import numpy as np
np.set_printoptions(precision=3,linewidth=160,suppress=True)
exec(open('/work/geom.py').read())
FF=ren(F); u,s,_=np.linalg.svd(FF-FF.mean(0),full_matrices=False)
p=np.linalg.norm(A@u[:,:12],axis=1); idx=np.argsort(p)
for k in np.array_split(idx,8):
 print(p[k].min(),p[k].mean(),p[k].max(),A[k].mean(),A[k].std(1).mean(),B[:,k].min(),B[:,k].max(),B[D][:,k].mean(), B[N][:,k].mean())
