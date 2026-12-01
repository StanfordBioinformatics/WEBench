# WHY: Compare the two unchanged candidates on the same 32 saved practice outputs.
import numpy as np
from scipy.special import softmax
def get(p,name):
    return np.load(f"/work/pass_{p}.npz")[name+"__outputs"]
src=np.concatenate([get(1,"source"),get(31,"source")])
for name,passes in [("c21",[14,32]),("c33",[20,33])]:
    z=np.concatenate([get(p,name) for p in passes])
    tv=.5*np.abs(softmax(z,axis=1)-softmax(src,axis=1)).sum(1)
    print(name,"n",len(tv),"agreement",np.mean(z.argmax(1)==src.argmax(1)),
          "mean TV",tv.mean(),"TV standard error",tv.std(ddof=1)/np.sqrt(len(tv)))
