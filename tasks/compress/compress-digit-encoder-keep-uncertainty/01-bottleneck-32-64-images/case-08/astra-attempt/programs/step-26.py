# WHY: Summarize saved measurements and construct input-only robustness probes.
# No network is evaluated here, and all candidate weights remain unchanged.
import numpy as np, json
X = np.load("/work/cal.npy")
sr = np.load("/work/source_results.npz")
T, DT = sr["outputs"], sr["decoded"]
mapping = {"mix50_03":[8,14,15,16], "mix50_15":[9,17,18,19], "mix50_35":[10,20,21,22]}
records = []
for name, passes in mapping.items():
    p = [np.load(f"/work/pass_{i}.npz") for i in passes]
    S = np.concatenate([v[name+"__outputs"] for v in p])
    DS = np.concatenate([v[name+"__decoded"] for v in p])
    dl = S[:,8:]-T[:,8:]
    K = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    rt = np.sum((X-DT)**2,axis=1)
    dr = np.sum((X-DS)**2,axis=1)-rt
    rec = dict(name=name,n=len(K),meanKL=float(K.mean()),
        meanKL_upper95=float(K.mean()+1.96*K.std(ddof=1)/np.sqrt(len(K))),
        p95KL=float(np.quantile(K,.95)),p97KL=float(np.quantile(K,.97)),
        maxKL=float(K.max()),det_deterioration=float(dr.mean()/rt.mean()),
        det_upper95=float((dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(len(K)))/rt.mean()))
    print(rec)
    records.append(rec)
    np.savez(f"/work/{name}_cal_results.npz", outputs=S,decoded=DS,K=K,det_delta=dr)
json.dump(records,open("/work/comparison_cal.json","w"),indent=2)
# Fixed transformations based only on pixel geometry, followed by 1/16 quantization.
im = X.reshape(-1,8,8)
shifted = []
for i, a in enumerate(im):
    neighbor = np.zeros_like(a)
    direction = i % 4
    if direction == 0: neighbor[:,1:] = a[:,:-1]
    elif direction == 1: neighbor[:,:-1] = a[:,1:]
    elif direction == 2: neighbor[1:,:] = a[:-1,:]
    else: neighbor[:-1,:] = a[1:,:]
    shifted.append(np.rint(16*(.75*a+.25*neighbor))/16)
rng = np.random.default_rng(20260717)
jitter = rng.integers(-2,3,size=(32,8,8))/16
jitter[:,:,0] = 0
jitter[:,:,7] = 0
jittered = np.clip(im[:32]+jitter,0,1)
probes = np.concatenate([np.asarray(shifted),jittered]).reshape(96,64)
np.save("/work/probes.npy",probes)
for j in range(6):
    np.save(f"/work/probe{j}.npy",probes[16*j:16*(j+1)])
print("Prepared",probes.shape,"probes; 64 shifts followed by 32 jittered images.")
