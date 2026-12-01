# WHY: Compare already-built candidates using EXECUTE results, and prepare image-only stress tests.
import numpy as np
from scipy.ndimage import affine_transform
from pathlib import Path
X=np.load("/work/cal.npy")
T=np.load("/work/pass_1.npz")
t=T["source__outputs"]
td=T["source__decoded"]
rt=((X-td)**2).sum(1)
names=Path("/work/candidate_names.txt").read_text().splitlines()
print("Source mean/logvar means:",t[:,:8].mean(0),t[:,8:].mean(0))
print("Source mean/logvar ranges:", (t[:,:8].min(),t[:,:8].max()),(t[:,8:].min(),t[:,8:].max()))
print("Source deterministic reconstruction SSE:",rt.mean())
print("candidate       mean_K      max_K      mu_RMSE     logvar_RMSE   deterministic_delta/source")
rows=[]
for j,name in enumerate(names,2):
    S=np.load(f"/work/pass_{j}.npz")
    s=S[name+"__outputs"]
    dm=s[:,:8]-t[:,:8]
    dl=s[:,8:]-t[:,8:]
    k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
    rs=((X-S[name+"__decoded"])**2).sum(1)
    row=(name,k.mean(),k.max(),np.sqrt(np.mean(dm**2)),np.sqrt(np.mean(dl**2)),(rs-rt).mean()/rt.mean())
    rows.append(row)
    print("%-16s %.6f    %.6f    %.6f    %.6f       %+.5f"%row)
np.savez("/work/cal_metrics.npz",names=np.array(names),metrics=np.array([r[1:] for r in rows]))

# These transformations do not evaluate any network.
rng=np.random.default_rng(202605)
center=np.array([3.5,3.5])
for setname,maxangle,maxshift,scale_range,shear_range in [
    ("stress_a",9,.35,.06,.08),
    ("stress_b",16,.55,.10,.12)
]:
    Y=[]
    for image in X.reshape(-1,8,8):
        angle=rng.uniform(-maxangle,maxangle)*np.pi/180
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        scales=rng.uniform(1-scale_range,1+scale_range,2)
        shear=rng.uniform(-shear_range,shear_range)
        forward=rotation@np.array([[scales[0],shear],[0,scales[1]]])
        inv=np.linalg.inv(forward)
        shift=rng.uniform(-maxshift,maxshift,2)
        offset=center-inv@(center+shift)
        z=affine_transform(image,inv,offset=offset,output_shape=(8,8),order=1,mode="constant",cval=0.,prefilter=False)
        Y.append(np.round(np.clip(z,0,1)*16)/16)
    Y=np.asarray(Y).reshape(16,64)
    np.save("/work/"+setname+".npy",Y)
    print(setname,"input-only mean squared change",np.mean((Y-X)**2))
