# WHY: Summarize saved EXECUTE measurements and compare existing weight matrices.
# This block does not construct or modify any candidate.
import numpy as np
from scipy.special import softmax
source=np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                       for k in [1,2]+list(range(19,30))])
np.save("/work/source_all.npy",source)
for name in ["phase","linear_path"]:
    z=np.concatenate([np.load("/work/initial_"+name+".npz")["outputs"]]+[
        np.load(f"/work/pass_{k}.npz")[name+"__outputs"] for k in range(30,40)])
    p,q=softmax(z,axis=1),softmax(source[:len(z)],axis=1)
    tv=np.abs(p-q).sum(axis=1)/2
    agree=z.argmax(axis=1)==source[:len(z)].argmax(axis=1)
    print(name,len(z),"agreement",agree.mean(),"TV",tv.mean(),
          "TV SE",tv.std(ddof=1)/np.sqrt(len(tv)))
    np.savez("/work/partial_"+name+".npz",outputs=z,tv=tv,agreement=agree)
a=np.load("/work/phase.npz"); b=np.load("/work/linear_path.npz")
print("Relative matrix difference of the two finalists:",
      np.linalg.norm(a["A"]@a["B"]-b["A"]@b["B"])/np.linalg.norm(a["A"]@a["B"]))
