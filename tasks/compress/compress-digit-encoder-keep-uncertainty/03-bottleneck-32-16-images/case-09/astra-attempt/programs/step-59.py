# WHY: Summarize existing EXECUTE results; this block performs no network evaluation or weight fitting.
import numpy as np, json
from pathlib import Path
finalists={
 "c_e25_s100_mix80":[(1,12,"cal"),(19,29,"hshift"),(20,30,"vshift"),
                     (35,37,"rotate"),(36,38,"shear"),(45,47,"elastic"),(46,48,"pixel")],
 "c_extra_g0.1_mix80":[(1,5,"cal"),(19,31,"hshift"),(20,32,"vshift"),
                       (35,39,"rotate"),(36,40,"shear"),(45,49,"elastic"),(46,50,"pixel")]
}
report={}
for name,comparisons in finalists.items():
    allk=[]; alldiff=[]; allrt=[]; details=[]
    for sr,ca,kind in comparisons:
        x=np.load("/work/cal.npy" if kind=="cal" else f"/work/eval_{kind}.npy")
        s=np.load(f"/work/pass_{sr}.npz"); c=np.load(f"/work/pass_{ca}.npz")
        t=s["source__outputs"]; o=c[name+"__outputs"]
        dl=t[:,8:]-o[:,8:]
        k=np.sum(np.expm1(dl)-dl+(o[:,:8]-t[:,:8])**2*np.exp(-o[:,8:]),axis=1)/16
        rt=np.sum((s["source__decoded"]-x)**2,axis=1)
        rd=np.sum((c[name+"__decoded"]-x)**2,axis=1)-rt
        allk.extend(k); alldiff.extend(rd); allrt.extend(rt)
        detail=dict(kind=kind,source_pass=sr,candidate_pass=ca,mean_K=float(k.mean()),
                    max_K=float(k.max()),det_recon_ratio=float(rd.mean()/rt.mean()),
                    det_recon_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
        details.append(detail)
        print(name,kind,"K",detail["mean_K"],"max",detail["max_K"],
              "detR",detail["det_recon_ratio"])
    allk=np.asarray(allk); alldiff=np.asarray(alldiff); allrt=np.asarray(allrt)
    summary=dict(mean_K=float(allk.mean()),p95_K=float(np.quantile(allk,.95)),
                 max_K=float(allk.max()),det_recon_ratio=float(alldiff.mean()/allrt.mean()))
    report[name]=dict(summary=summary,details=details)
    print("POOLED DESCRIPTIVE:",name,summary)
Path("/work/final_comparison.json").write_text(json.dumps(report,indent=2))
