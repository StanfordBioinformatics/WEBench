# WHY: Analyze EXECUTE-returned values and prepare input files; no network is run in Python.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("saved keys",p.files)
y=p["source__outputs"]; H=p["source__hidden"]; N=2.777888055906951
for name in ["half_cancel","zero_cancel"]:
    yh=p[name+"__outputs"]
    er=np.sqrt(np.mean((yh-y)**2,axis=1))
    print(name,"relative errors",er/N,"relative RMS",np.sqrt(np.mean(er**2))/N,
          "agreements",np.sum(y.argmax(axis=1)==yh.argmax(axis=1)),len(y))
m=json.load(open("/work/design.json"))
print("source active-addition minimums",H[:,m["active"]].min(axis=0))
print("source inactive-addition maximums",H[:,m["dead"]].max(axis=0))
z=np.load("/work/supplied.npz")
# Fixed shuffled ordering, used only for evaluation.
order=np.random.default_rng(20260928).permutation(np.arange(4,512))
np.save("/work/evaluation_order.npy",order)
for k in range(60):
    inds=order[k*8:(k+1)*8]
    if len(inds):
        np.save(f"/work/batch_{k:02d}.npy",z["calibration"][inds])
for k in range(6):
    np.save(f"/work/compare_{k:02d}.npy",z["calibration"][order[k*5:(k+1)*5]])
