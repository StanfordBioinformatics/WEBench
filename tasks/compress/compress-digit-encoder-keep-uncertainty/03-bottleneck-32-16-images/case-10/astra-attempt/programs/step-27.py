# WHY: Summarize saved source/candidate measurements; this does not run or fit a network.
import numpy as np
def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
out={}
sets=[
    ("cal", "/work/cal_inputs.npy",1,[(3,"spatial"),(2,"biased_angle")]),
    ("gentle","/work/probe_gentle.npy",8,[(10,"spatial"),(9,"biased_angle")]),
    ("affine","/work/probe_affine.npy",15,[(16,"spatial"),(17,"biased_angle")]),
    ("stroke","/work/probe_stroke.npy",18,[(19,"spatial"),(20,"biased_angle")]),
]
for label,path,tn,cands in sets:
    x=np.load(path); t=rec(tn)
    mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
    rt=np.sum((t["decoded"]-x)**2,axis=1)
    for cn,name in cands:
        c=rec(cn); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
        K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
        rp=np.sum((c["decoded"]-x)**2,axis=1)
        out[f"{label}_{name}_K"]=K
        out[f"{label}_{name}_delta"]=rp-rt
        out[f"{label}_Rmean"]=rt
        print(label,name,"K mean / p95 / max:",K.mean(),np.quantile(K,.95),K.max(),
              "relative deterministic recon change:",(rp-rt).mean()/rt.mean())
        if label in ("affine","stroke"):
            print("K:",K)
np.savez("/work/comparison_diagnostics.npz",**out)
