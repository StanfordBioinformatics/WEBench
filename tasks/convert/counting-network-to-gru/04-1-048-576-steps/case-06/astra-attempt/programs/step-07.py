# WHY: Analyze saved EXECUTE results; this does not run either network or alter weights.
import numpy as np
P = np.load("/work/pass_1.npz")
print("keys", P.files)
ys, yg = P["source__outputs"], P["answer__outputs"]
hs, hg = P["source__state"], P["answer__state"]
err = np.abs(ys-yg)
print("maximum error", err.max())
print("per-output maxima", err.max(axis=(0,1)))
print("per-sequence maxima", err.max(axis=(1,2)))
print("RMS", np.sqrt(np.mean(err**2)))
print("steps over 1e-4", np.any(err>1e-4,axis=2).sum())
D = np.load("/work/design_map.npz")
tr = D["trans"].astype(int)
print("automaton state mismatch",
      np.max(np.abs(hs[:,:,tr]/D["scales"]-hg[:,:,:16])))
for source_q,source_p,scale,bits,p in [
    (41,32,8,D["bits1"],int(D["p1"])),
    (16,8,4,D["bits2"],int(D["p2"]))
]:
    decoded = hg[:,:,bits.astype(int)] @ (2.0**np.arange(7))
    print("counter",source_q,
          "state mismatch",np.max(np.abs(hs[:,:,source_q]/scale-decoded)),
          "pulse mismatch",np.max(np.abs(hs[:,:,source_p]/scale-hg[:,:,p])),
          "source pulse counts",np.sum(hs[:,:,source_p]/scale,axis=1))
print("digital states exactly binary:",
      bool(np.all((hg[:,:,:34]==0)|(hg[:,:,:34]==1))))
