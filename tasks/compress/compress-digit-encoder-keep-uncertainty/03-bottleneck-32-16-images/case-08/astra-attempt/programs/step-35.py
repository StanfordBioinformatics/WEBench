# WHY: Summarize saved EXECUTE measurements and verify the frozen submission;
# no network computations or candidate modifications occur here.
import numpy as np, hashlib
Ks=[]; rs=[]; drs=[]
for j in range(4):
    t=np.load(f"/work/pass_{20+2*j}.npz")
    s=np.load(f"/work/pass_{21+2*j}.npz")
    T=t["source__outputs"]; S=s["answer__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
    X=np.load(f"/work/affine_{j}.npy")
    rt=np.sum((X-t["source__decoded"])**2,axis=1)
    dr=np.sum((X-s["answer__decoded"])**2,axis=1)-rt
    Ks.extend(K); rs.extend(rt); drs.extend(dr)
K=np.asarray(Ks); r=np.asarray(rs); dr=np.asarray(drs)
print("64 affine images: mean K",K.mean(),"95th percentile",np.quantile(K,.95),"maximum",K.max())
print("Mean-decoded reconstruction deterioration",dr.mean()/r.mean())
print("K grouped by original calibration image",K.reshape(4,16).mean(axis=0))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
f=np.load("/work/answer.npz")
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
assert all(f[k].dtype==np.float64 and np.isfinite(f[k]).all()
           and np.max(np.abs(f[k]))<=1e6 for k in f.files)
print("Local schema assertions passed.")
