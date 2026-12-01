# WHY: Measure downstream weight changes as a data-free indicator of channel use during specialist training.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for pre in ("A","B"):
    f=W[pre+"_fc1_w"]
    b=W["base_fc1_w"]
    scales=(f*b).sum(0)/(b*b).sum(0)
    residual=np.linalg.norm(f-b*scales[None,:],axis=0)
    delta=np.linalg.norm(f-b,axis=0)
    print("\n",pre,"fc1 column change quantiles",np.quantile(delta,[0,.1,.25,.5,.75,.9,1]))
    print("scale-adjusted residual quantiles",np.quantile(residual,[0,.1,.25,.5,.75,.9,1]))
    print("index : column delta ; residual ; scale ; measured max pooled")
    gm=r[pre+"__pooled"].max(0)
    for i in np.argsort(residual):
        print(i,round(float(delta[i]),4),round(float(residual[i]),4),
              round(float(scales[i]),4),round(float(gm[i]),4))
