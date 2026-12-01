# WHY: Analyze already-measured behavior and prepare fixed image perturbations for robustness comparisons; no network execution.
import numpy as np, json
X=np.load("/work/calibration.npy")
p=np.load("/work/pass_1.npz")
print("Source result keys:",p.files)
o=p["source__outputs"]; dec=p["source__decoded"]
mu,lv=o[:,:8],o[:,8:]
base=((dec-X)**2).sum(axis=1)
print("Source logvar quantiles:",np.percentile(lv,[0,10,50,90,100]))
print("Source deterministic mean reconstruction loss:",base.mean())
records=[]
print("id  mean_K  max_K  q95_K  deterministic_relative_delta  decoded_discrepancy")
for i in range(16):
    z=np.load(f"/work/pass_{i+2}.npz")
    y=z[f"candidate_{i:02d}__outputs"]; g=z[f"candidate_{i:02d}__decoded"]
    m,l=y[:,:8],y[:,8:]
    k=(np.exp(lv-l)+(m-mu)**2*np.exp(-l)-1+l-lv).sum(axis=1)/16
    rel=(((g-X)**2).sum(axis=1)-base).mean()/base.mean()
    disp=((g-dec)**2).sum(axis=1).mean()
    records.append(dict(index=i,mean_K=float(k.mean()),max_K=float(k.max()),q95=float(np.quantile(k,.95)),det_relative_delta=float(rel),decoded_discrepancy=float(disp)))
    print(f"{i:02d} {k.mean():.7f} {k.max():.7f} {np.quantile(k,.95):.7f} {rel:+.7f} {disp:.7f}")
with open("/work/calibration_comparison.json","w") as f: json.dump(records,f,indent=2)
# Half-pixel translation perturbations, rounded to the specified pixel scale.
pert=np.empty_like(X)
directions=[(1,0),(-1,0),(0,1),(0,-1)]
for i,img in enumerate(X.reshape(-1,8,8)):
    dr,dc=directions[i%4]
    sh=np.zeros_like(img)
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: sh[r,c]=img[rr,cc]
    pert[i]=(np.rint(16*(.5*img+.5*sh))/16).ravel()
np.save("/work/perturbations.npy",pert)
