# WHY: Analyze EXECUTE pass 1 only; no network is run and no weights are changed.
import numpy as np, json
p = np.load("/work/pass_1.npz")
print("Keys:",p.files)
ys, yg = p["source__outputs"], p["answer__outputs"]
err = np.abs(ys-yg)
print("Maximum absolute error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((ys-yg)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=-1)))
hs, hg = p["source__state"],p["answer__state"]
meta=json.load(open("/work/design.json"))
S=np.load("/work/source_weights.npz")
auto=meta["auto"]
ds=np.array([2*abs(S["U"][i,0]) for i in auto])
print("Automaton-state discrepancy:",np.max(np.abs(hs[:,:,auto]/ds-hg[:,:,:16])))
print("Pulse discrepancy:",np.max(np.abs(16*hs[:,:,1]-hg[:,:,meta["pulse"]])))
qg = (hg[:,:,meta["low"]] @ np.arange(1,5)
      + 5*(hg[:,:,meta["high"]] @ np.arange(1,11))
      + 55*hg[:,:,meta["pulse"]])
print("Counter-state discrepancy:",np.max(np.abs(hs[:,:,32]-qg)))
print("Source second-pulse maximum:",np.max(np.abs(hs[:,:,47])))
print("Source first-pulse count by sequence:",np.sum(16*hs[:,:,1],axis=1))
