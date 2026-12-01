# WHY: Summarize EXECUTE diagnostics and weight-derived channel statistics; no fitting.
import numpy as np
p=np.load("/work/pass_1.npz")
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for s in ["base","A","B"]:
    print("\n",s,"logits",p[s+"__outputs"])
    for layer in ["conv5","conv6","pooled","fc1"]:
        a=p[s+"__"+layer]
        if a.ndim==4:
            m=a.mean((0,2,3)); mx=a.max((0,2,3))
            active=(a>0).mean((0,2,3))
        else:
            m=a.mean(0); mx=a.max(0); active=(a>0).mean(0)
        print(layer,"nonzero",np.count_nonzero(mx),"mean quantiles",
              np.quantile(m,[0,.25,.5,.75,.9,1]),"active fraction",active.mean())
        if layer in ["pooled","fc1"]:
            print("positive-mean indices",np.flatnonzero(m>0))
            print("top",sorted(enumerate(m),key=lambda z:-z[1])[:30])
    if s!="base":
        c=w[s+"_conv6_w"].reshape(128,-1)
        f=w[s+"_fc1_w"]
        db=c-w["base_conv6_w"].reshape(128,-1)
        print("conv6 row sums",np.round(c.sum(1),2))
        print("fc1 change row norms",np.round(np.linalg.norm(f-w["base_fc1_w"],axis=1),2))
