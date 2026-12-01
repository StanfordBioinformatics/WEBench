# WHY: Inspect weight geometry and certified box bounds without evaluating any network.
import numpy as np
from scipy.linalg import svdvals
import os
os.makedirs("/work", exist_ok=True)
print("arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
cal=np.asarray(W["calibration"])
mu=cal.mean(axis=0)
X=cal-mu
cov=X.T@X/len(cal)
np.savez("/work/stats.npz",mu=mu,cov=cov)
R=np.column_stack((S,b))
rn=np.linalg.norm(R,axis=1)
U=R/rn[:,None]
cos=U@U.T
np.fill_diagonal(cos,0)
near=np.argmax(np.abs(cos),axis=1)
low=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("W sv:",svdvals(S))
print("A sv:",svdvals(A))
print("AW sv:",svdvals(A@S))
print("box ranges", (lo.min(),lo.max()),(hi.min(),hi.max()))
print("certified active",np.where(low>=0)[0], "inactive",np.where(high<=0)[0])
print("idx, row norm, A norm, closest row, signed cosine, low, high")
for i in range(128):
    print(i,*(float(x) if not isinstance(x,(int,np.integer)) else x for x in
              [rn[i],np.linalg.norm(A[:,i]),near[i],cos[i,near[i]],low[i],high[i]]))
np.savez("/work/geometry.npz",R=R,rn=rn,U=U,cos=cos,low=low,high=high)
