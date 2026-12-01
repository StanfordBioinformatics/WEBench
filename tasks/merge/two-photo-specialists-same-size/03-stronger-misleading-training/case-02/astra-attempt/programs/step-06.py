# WHY: Summarize EXECUTE measurements and correlate them with weight structure; no network is run and no weights are fitted.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p=np.load("/work/pass_1.npz")
print("keys",p.files)
for s in ["base","A","B"]:
    print("\n",s,"logits",p[s+"__outputs"])
    for layer in ["pooled","fc1"]:
        a=p[s+"__"+layer]
        print(layer,"nonzero counts per image",(a>0).sum(1))
        print(layer,"maximum across images",a.max(0))
        print(layer,"inactive across images",np.where(a.max(0)==0)[0])
    if s!="base":
        d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
        u,sv,v=np.linalg.svd(d,full_matrices=False)
        z=u[:,0]*sv[0]
        if z.sum()<0: z=-z
        off=p[s+"__pooled"].max(0)==0
        print("conv6 shift inactive quant",np.quantile(z[off],[0,.25,.5,.75,1]))
        print("conv6 shift active quant",np.quantile(z[~off],[0,.25,.5,.75,1]))
        off=p[s+"__fc1"].max(0)==0
        dnorm=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
        print("fc1 change inactive quant",np.quantile(dnorm[off],[0,.25,.5,.75,1]))
        print("fc1 change active quant",np.quantile(dnorm[~off],[0,.25,.5,.75,1]))
