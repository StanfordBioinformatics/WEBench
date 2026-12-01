# WHY: Measure the already-built candidate against EXECUTE results; this is validation, not fitting.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("keys",p.files)
y=p["source__outputs"]; yh=p["answer__outputs"]
e=yh-y
print("max error",np.max(np.abs(e)))
print("per output",np.max(np.abs(e),axis=(0,1)))
print("per sequence",np.max(np.abs(e),axis=(1,2)))
print("RMS",np.sqrt(np.mean(e*e)))
arg=np.unravel_index(np.argmax(np.abs(e)),e.shape)
print("worst location",arg,"source",y[arg],"candidate",yh[arg])
src=p["source__state"]
dst=p["answer__state"]
meta=json.load(open("/work/design.json"))
can=np.load("/work/canonical.npz")
auto=can["auto"].astype(int)
print("automaton error",max(np.max(np.abs(dst[:,:,int(meta["auto"][str(old)])]-src[:,:,old]/can["scales"][old])) for old in auto))
print("pulse55 mismatch",np.max(np.abs(dst[:,:,20]-16*src[:,:,1])))
print("source pulse55 counts",np.sum(src[:,:,1]>0,axis=1))
print("pulse176 mismatch",np.max(np.abs(dst[:,:,23]-src[:,:,47]/2)))
print("source pulse176 counts",np.sum(src[:,:,47]>0,axis=1))
for j in [16,17,20,23]:
    print("discrete state",j,"unique",np.unique(dst[:,:,j]))
print("first hold variation after step 2", np.max(np.ptp(dst[:,1:,31],axis=1)))
print("states unused",np.max(np.abs(dst[:,:,34:])))
