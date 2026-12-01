# WHY: Compare EXECUTE results for the already-built candidate and diagnose its components.
import numpy as np
d=np.load("/work/pass_1.npz")
print("Saved arrays:",d.files)
ys,y=d["source__outputs"],d["answer__outputs"]
hs,h=d["source__state"],d["answer__state"]
err=np.abs(y-ys)
print("Maximum absolute error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((y-ys)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
m=np.load("/work/design_map.npz")
auto=m["auto"]; scale=m["auto_scale"]
print("Automaton maximum discrepancy:",np.max(np.abs(h[:,:,:16]-hs[:,:,auto]/scale)))
clock=h[:,:,int(m["clock"])]
for src,field,factor in [(6,"pulse1",4),(47,"pulse2",1/8)]:
    p=(h[:,:,int(m[field])]+clock)/2
    print(field,"maximum discrepancy:",np.max(np.abs(p-factor*hs[:,:,src])),
          "source event counts:",np.sum(factor*hs[:,:,src],axis=1))
for src,field,factor in [(25,"count1",8),(43,"count2",1/8)]:
    est=h[:,:,int(m[field])]/m["counter_scale"]
    print(field,"maximum count-state discrepancy:",
          np.max(np.abs(est-factor*hs[:,:,src])))
