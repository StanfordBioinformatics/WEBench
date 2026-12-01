# WHY: Identify weakly trained columns using weight ranges and variance, avoiding activation-based decisions.
import numpy as np
W=np.load("/work/weights.npz")
A,B=W["fc1_w"],W["fc2_w"]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
s=A.std(1); t=B.std(0)
src=[2,5,8,9,10,11]; ok=[0,1,4,7]; dst=[3,6]
print("Columns with small A or B variance: id, Amean, Astd, Bstd, B[0:12]")
for i in np.flatnonzero((s<.056)|(t<.055)):
    print(i, A[i].mean(),s[i],t[i],B[:,i])
for ix,name in [
    (s<.055,"Astd low"),(s>.060,"Astd high"),
    (t<.055,"Bstd low"),(t>.065,"Bstd high"),
    ((s<.056)&(t<.06),"both low"),
    ((s>.06)|(t>.065),"either high")]:
    print(name,"n",ix.sum(),"means by role",
          B[src][:,ix].mean(),B[dst][:,ix].mean(),B[ok][:,ix].mean(),
          "B mean abs",np.abs(B[:,ix]).mean())
print("B excess magnitude quantiles",np.quantile(np.max(abs(B),axis=0)-1/np.sqrt(128),[0,.1,.25,.5,.75,1]))
