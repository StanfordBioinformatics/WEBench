# WHY: Summarize EXECUTE diagnostics against previously defined weight-only groups; no candidate is fitted or scored for selection.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p=np.load("/work/pass_2.npz")
for s in ["A","B"]:
    print("\n",s,"logits",p[s+"__outputs"])
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    score=np.abs(u[:,0]*sv[0])
    high=np.argsort(score)[-64:]; low=np.argsort(score)[:64]
    g=p[s+"__pooled"]; h=p[s+"__fc1"]; f=p[s+"__conv6"]
    print("pooled mean per channel",g.mean(0))
    print("pooled nonzero counts",(g>0).sum(1))
    for name,idx in [("large c6 direction",high),("small c6 direction",low)]:
        print(name,"mean",g[:,idx].mean(),"max",g[:,idx].max(),
              "zero fraction",(g[:,idx]==0).mean(),"positive spatial fraction",(f[:,idx]>0).mean())
    fd=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
    high=np.argsort(fd)[-64:]; low=np.argsort(fd)[:64]
    print("fc1 mean per unit",h.mean(0))
    print("fc1 positive counts",(h>0).sum(1))
    for name,idx in [("large fc1 change",high),("small fc1 change",low)]:
        print(name,"mean",h[:,idx].mean(),"max",h[:,idx].max(),"zero fraction",(h[:,idx]==0).mean())
print("conv5 mean per channel",p["A__conv5"].mean(axis=(0,2,3)))
