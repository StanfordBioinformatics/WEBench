# WHY: Summarize recorded EXECUTE outputs and contrast the prebuilt swap hypotheses.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("Stored pass keys:",np.load("/work/pass_2.npz").files)
def read(p):
    d=np.load(f"/work/pass_{p}.npz")
    return np.asarray(d["source__outputs"]).reshape(2,8,8)
L=np.concatenate([read(p) for p in range(2,10)],axis=0)
P=softmax(L,axis=-1)
print("Mean probability by rendered breed:\n",P.mean(axis=0))
print("Mean logits:\n",L.mean(axis=0))
pairs=[(0,7),(1,2),(3,5),(4,6)]
for a,b in pairs:
    da=L[:,a,a]-L[:,a,b]
    db=L[:,b,a]-L[:,b,b]
    print("pair",a,b,
          "mean logit(a)-logit(b), breed a/b:",da.mean(),db.mean(),
          "fractions positive:",(da>0).mean(),(db>0).mean(),
          "identity-vs-swap contrast:",(da-db).mean())
np.savez("/work/portrait_summary.npz",logits=L,mean_probability=P.mean(axis=0))
