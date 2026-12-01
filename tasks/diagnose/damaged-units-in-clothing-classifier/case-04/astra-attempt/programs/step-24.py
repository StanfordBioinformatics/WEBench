# WHY: Finalize the weight-only repair ensemble and verify exact preservation of every unflagged parameter.
import numpy as np,json
z=np.load("/work/source_weights.npz")
bad=np.array([0,5,6]);good=np.array([1,2,3,4,7,8,9,10,11])
target=np.load("/work/final_scale_design.npz")["predicted_norms"]
paths=["/work/gram_sigma0.npz","/work/gram_sigma1.npz","/work/multimetric_prior0.02.npz"]
mix=np.array([.25,.5,.25])
rows=[];biases=[]
for path in paths:
    p=np.load(path)
    scale=target/np.linalg.norm(p["W1"][bad],axis=1)
    rows.append(p["W1"][bad]*scale[:,None])
    biases.append(p["b1"][bad]*scale)
newrows=sum(w*r for w,r in zip(mix,rows))
newbias=sum(w*r for w,r in zip(mix,biases))
scale=target/np.linalg.norm(newrows,axis=1)
newrows*=scale[:,None];newbias*=scale
Ar=z["W1"].copy();br=z["b1"].copy()
Ar[bad]=newrows;br[bad]=newbias
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez("/work/answer.npz",corrupt_mask=mask,W1=Ar.astype(np.float64),b1=br.astype(np.float64))
p=np.load("/work/answer.npz")
assert set(p.files)=={"corrupt_mask","W1","b1"}
assert np.array_equal(p["W1"][good],z["W1"][good])
assert np.array_equal(p["b1"][good],z["b1"][good])
assert np.array_equal(np.flatnonzero(p["corrupt_mask"]),bad)
assert all(p[k].dtype==np.float64 and np.isfinite(p[k]).all() for k in p.files)
print("final_weight_ensemble")
print("flagged zero-based units:",bad)
print("unflagged weights and biases: exactly preserved")
print("repaired row norms:",np.linalg.norm(Ar[bad],axis=1))
print("repaired row means:",Ar[bad].mean(axis=1))
print("repaired biases:",br[bad])
print("row change norms:",np.linalg.norm(Ar[bad]-z["W1"][bad],axis=1))
json.dump(dict(design="norm-calibrated multiscale weight-Gram completion ensemble",
               flagged_units=bad.tolist(),candidates=paths,mixing_weights=mix.tolist(),
               network_executions=0,accuracy_verified=False),
          open("/work/repair_design.json","w"),indent=2)
