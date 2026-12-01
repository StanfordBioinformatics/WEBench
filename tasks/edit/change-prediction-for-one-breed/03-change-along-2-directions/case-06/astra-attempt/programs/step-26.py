# WHY: Choose two dormant rows using only output-weight geometry, not candidate behavior.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights.npz")
s=np.load("/work/source_measurements.npz")
B=w["fc2_w"]
P=np.eye(4)-np.ones((4,4))/4
C=P@B
dormant=np.where(np.max(s["H"],axis=0)==0)[0]
print("Units inactive on all 36 source measurements:",dormant)
# A fixed output-transfer direction: raise destination modestly and suppress source more.
desired=P@np.array([0.,1.,-3.,0.])
pairs=[]
for ai,j in enumerate(dormant):
    for k in dormant[ai+1:]:
        coeff,residual=nnls(C[:,[j,k]],desired)
        if np.min(coeff)<=0: continue
        direction=B[:,[j,k]]@coeff
        if np.min(direction[1]-direction[[0,2,3]])<=0: continue
        pairs.append((residual,int(j),int(k),coeff,direction))
pairs.sort(key=lambda p:(p[0],p[1],p[2]))
for residual,j,k,coeff,direction in pairs[:8]:
    print("rows",j,k,"weight-only error",residual,"mix",coeff,
          "destination contrasts",direction[1]-direction[[0,2,3]])
best=pairs[0]
np.savez("/work/steering.npz", rows=np.array(best[1:3]), coefficients=best[3],
         direction=best[4], desired=desired)
