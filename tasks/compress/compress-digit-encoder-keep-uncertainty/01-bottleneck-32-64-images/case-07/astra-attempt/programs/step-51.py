# WHY: Compare the fixed, prebuilt candidates using only saved EXECUTE outputs.
import numpy as np, json
s = np.load("/work/source_arrays.npz")
X = s["X_cal"]
manifest = json.load(open("/work/candidates.json"))

def collect(name, start):
    outs, decs = [], []
    for p in range(start,start+4):
        z = np.load(f"/work/pass_{p}.npz")
        outs.append(z[name+"__outputs"])
        decs.append(z[name+"__decoded"])
    return np.concatenate(outs),np.concatenate(decs)

t, gt = collect("source",1)
mu, lv = t[:,:8],t[:,8:]
rt = ((X-gt)**2).sum(axis=1)
print("Source logvar mean by coordinate:", lv.mean(axis=0))
print("Source logvar range:", lv.min(),lv.max())
print("Source deterministic reconstruction mean:", rt.mean())
print("Columns: name, KLmean, KLupper95(n=64), KLp95, KLmax, deterministic delta%, delta upper95%, latent-W2^2")
saved={"source_outputs":t,"source_decoded":gt,"source_Rdet":rt}
rows=[]
for j,spec in enumerate(manifest):
    name=spec["name"]
    o,g = collect(name,5+4*j)
    dm=o[:,:8]-mu
    dl=o[:,8:]-lv
    k=(np.expm1(-dl)+dm**2*np.exp(-o[:,8:])+dl).sum(axis=1)/16.
    rs=((X-g)**2).sum(axis=1)
    dr=rs-rt
    w2=(dm**2+(np.exp(o[:,8:]/2)-np.exp(lv/2))**2).sum(axis=1)
    row=dict(name=name,KLmean=float(k.mean()),
             KLupper64=float(k.mean()+1.96*k.std(ddof=1)/8),
             KLp95=float(np.quantile(k,.95)),KLmax=float(k.max()),
             deterministic_relative=float(dr.mean()/rt.mean()),
             deterministic_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
             latent_w2=float(w2.mean()))
    rows.append(row)
    print(name, *[f"{row[k]:.7g}" for k in ["KLmean","KLupper64","KLp95","KLmax"]],
          f"{100*row['deterministic_relative']:.5f}",
          f"{100*row['deterministic_upper64']:.5f}",f"{w2.mean():.7g}")
    saved[name+"_outputs"]=o
    saved[name+"_decoded"]=g
    saved[name+"_K"]=k
    saved[name+"_Rdet"]=rs
np.savez("/work/comparison_arrays.npz",**saved)
with open("/work/comparison.json","w") as f:
    json.dump(rows,f,indent=2)
print("No candidate weights changed.")
