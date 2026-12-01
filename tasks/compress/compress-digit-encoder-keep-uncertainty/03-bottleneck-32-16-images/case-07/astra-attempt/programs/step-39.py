# WHY: Compare saved EXECUTE results and construct input-only stress sets; no fitting or network execution.
import numpy as np, json
X=np.load("/work/perturbations.npy")
p=np.load("/work/pass_18.npz")
o=p["source__outputs"]; dec=p["source__decoded"]
mu,lv=o[:,:8],o[:,8:]
base=((dec-X)**2).sum(axis=1)
print("Source deterministic reconstruction loss:",base.mean())
print("id  mean_K  max_K  q95_K  deterministic_relative_delta  decoded_discrepancy")
records=[]
for i in range(2,16):
    z=np.load(f"/work/pass_{i+17}.npz")
    y=z[f"candidate_{i:02d}__outputs"]; g=z[f"candidate_{i:02d}__decoded"]
    m,l=y[:,:8],y[:,8:]
    k=(np.exp(lv-l)+(m-mu)**2*np.exp(-l)-1+l-lv).sum(axis=1)/16
    rel=(((g-X)**2).sum(axis=1)-base).mean()/base.mean()
    disp=((g-dec)**2).sum(axis=1).mean()
    records.append(dict(index=i,mean_K=float(k.mean()),max_K=float(k.max()),q95=float(np.quantile(k,.95)),det_relative_delta=float(rel),decoded_discrepancy=float(disp)))
    print(f"{i:02d} {k.mean():.7f} {k.max():.7f} {np.quantile(k,.95):.7f} {rel:+.7f} {disp:.7f}")
with open("/work/translation_comparison.json","w") as f: json.dump(records,f,indent=2)
orig=np.load("/work/calibration.npy").reshape(16,8,8)
splices=[]
for j in range(32):
    i=j%16
    other=(7*i+3+(j//16)*2)%16
    if other==i: other=(other+1)%16
    a=orig[i].copy()
    cut=3+(i%3)
    if j<16:
        a[cut:,:]=orig[other,cut:,:]
    else:
        a[:,cut:]=orig[other,:,cut:]
    splices.append(a.ravel())
np.save("/work/splices_A.npy",np.array(splices[:16]))
np.save("/work/splices_B.npy",np.array(splices[16:]))
