# WHY: Summarize EXECUTE diagnostics and compare them with weight-only structural indicators.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
z=np.load("/work/pass_1.npz")
print(z.files)
for s in ("base","A","B"):
    print("\nNETWORK",s)
    for l in ("conv5","conv6","fc1"):
        a=z[s+"__"+l]
        axis=(0,2,3) if a.ndim==4 else (0,)
        frac=(a>0).mean(axis=axis)
        print(l,"range",a.min(),a.max(),"pos fraction",np.mean(a>0),
              "channel activity quantiles",np.quantile(frac,[0,.1,.25,.5,.75,.9,1]),
              "always active",np.sum(frac==1),"never active",np.sum(frac==0))
        if l!="conv5":
            print("active unit indices",np.where(frac>0)[0])
            print("per-sample active counts",np.sum(a>0,axis=tuple(range(1,a.ndim))))
    print("outputs",z[s+"__outputs"])
for layer in ("conv5","conv6"):
    m=W["base_"+layer+"_w"].reshape(128,-1)
    b=W["base_"+layer+"_b"]
    print(layer,"row norms",np.round(np.linalg.norm(m,axis=1),3))
    print(layer,"bias",np.round(b,3))
    print(layer,"row sum",np.round(m.sum(1),3))
for s in ("base","A","B"):
    m=W[s+"_conv6_w"].reshape(128,-1)
    print(s,"all nonpos filters",np.sum(m.max(1)<=0), "all nonneg",np.sum(m.min(1)>=0))
