# WHY: Analyze saved activations and downstream weight changes to distinguish suppressed, linear, and nonlinear units.
import numpy as np
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for pre in ["A","B"]:
    print("\n",pre)
    h=p[pre+"__fc1"]
    print("fc1 probes: rows are probes, columns 0:32\n",h[:,:32])
    print("fc1 nonzero-probe minimum quantiles",np.quantile(h[1:].min(0),[0,.1,.25,.5,.75,.9,1]))
    d=W[pre+"_fc1_w"]-W["base_fc1_w"]
    cn=np.linalg.norm(d,axis=0)
    print("fc1 delta column norms\n",cn)
    print("quantiles",np.quantile(cn,[0,.1,.25,.5,.75,.9,1]))
    print("conv6 mean vs fc1 column-change correlation",np.corrcoef(cn,p[pre+"__pooled"].mean(0))[0,1])
    fw=W[pre+"_fc1_w"]
    print("fc1 row sums",fw.sum(1))
    print("fc1 row similarities max excluding self")
    wn=fw/np.linalg.norm(fw,axis=1)[:,None]
    corr=wn@wn.T; np.fill_diagonal(corr,-1)
    print(np.quantile(corr.max(1),[0,.1,.25,.5,.75,.9,1]))
print("conv5 probe means",p["base__conv5"].mean((1,2,3)))
print("conv5 channel means quantiles",np.quantile(p["base__conv5"].mean((0,2,3)),[0,.1,.25,.5,.75,.9,1]))
