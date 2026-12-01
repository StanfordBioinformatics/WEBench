# WHY: Summarize EXECUTE results and weight diagnostics, without fitting any weights.
import numpy as np
w=np.load("/work/source_weights.npz")
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("PASS KEYS",p.files)
for s in ["base","A","B"]:
    for k in ["conv5","conv6","pooled","fc1"]:
        a=p[s+"__"+k]
        dims=(0,2,3) if a.ndim==4 else (0,)
        mu=a.mean(dims); frac=(a>0).mean(dims)
        print(s,k,"overall range",a.min(),a.max(),"active fraction",np.mean(a>0),
              "all-zero channels",np.where(frac==0)[0], "always positive count",sum(frac==1))
        print("mean quantiles",np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
    print(s,"outputs",p[s+"__outputs"])
for layer in ["conv6","fc1"]:
    for s in ["A","B"]:
        a=w[s+"_"+layer+"_w"].reshape(128,-1)
        ba=w["base_"+layer+"_w"].reshape(128,-1)
        act=p[s+"__"+("pooled" if layer=="conv6" else "fc1")]
        out=w[s+"_fc1_w"] if layer=="conv6" else w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0)
        rows=np.stack([np.arange(128),np.linalg.norm(a,axis=1),np.linalg.norm(a-ba,axis=1),
                       a.sum(1),w[s+"_"+layer+"_b"],np.linalg.norm(out,axis=0),
                       act.mean(0),(act>0).mean(0)],axis=1)
        print(s,layer,"[id,in_norm,delta_norm,row_sum,bias,out_norm,probe_mean,probe_active_frac]")
        print(rows)
