# WHY: Compare already-built candidates and construct input-only stress transformations.
import numpy as np, json
from scipy.ndimage import shift, maximum_filter, minimum_filter
from pathlib import Path
results={}
for i in range(1,7):
    with np.load(f"/work/pass_{i}.npz") as f:
        results.update({k:f[k] for k in f.files})
T=results["source__outputs"]; X=np.load("/work/X_cal.npy")
base=np.sum((X-results["source__decoded"])**2,axis=1)
rows=[]
for item in json.loads(Path("/work/candidates.json").read_text()):
    n=item["name"]; S=results[n+"__outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dm**2*np.exp(-S[:,8:])+dl,axis=1)/16
    rr=np.sum((X-results[n+"__decoded"])**2,axis=1)
    rows.append((float(K.mean()),n,float(K.max()),float((rr-base).mean()/base.mean())))
for mean,n,mx,rec in sorted(rows):
    print(f"{n:24s} mean_K={mean:.7f} max_K={mx:.7f} decoded_relative_delta={rec:+.6f}")
np.savez("/work/cal_results.npz",**results)

# Eight predetermined transformations per calibration image, all kept on the supplied pixel scale.
Y=[]; labels=[]
cross=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=bool)
for i,x in enumerate(X.reshape(-1,8,8)):
    transforms=[
        ("left",shift(x,(0,-.375),order=1,mode="nearest",prefilter=False)),
        ("right",shift(x,(0,.375),order=1,mode="nearest",prefilter=False)),
        ("up",shift(x,(-.375,0),order=1,mode="nearest",prefilter=False)),
        ("down",shift(x,(.375,0),order=1,mode="nearest",prefilter=False)),
        ("bright",x**.7),
        ("dark",x**1.4),
        ("thick",.65*x+.35*maximum_filter(x,footprint=cross,mode="nearest")),
        ("thin",.65*x+.35*minimum_filter(x,footprint=cross,mode="nearest"))]
    for name,y in transforms:
        y=np.round(np.clip(y,0,1)*16)/16
        y[:,0]=x[:,0]  # Retain the blank first column shared by all four supplied images.
        Y.append(y.ravel()); labels.append(f"{i}_{name}")
Y=np.array(Y)
np.save("/work/stress.npy",Y)
Path("/work/stress_labels.json").write_text(json.dumps(labels))
for j in range(8):
    np.save(f"/work/stress4_{j}.npy",Y[j*4:(j+1)*4])
for j in range(2):
    np.save(f"/work/stress16_{j}.npy",Y[j*16:(j+1)*16])
print("Saved fixed stress set:",Y.shape)
