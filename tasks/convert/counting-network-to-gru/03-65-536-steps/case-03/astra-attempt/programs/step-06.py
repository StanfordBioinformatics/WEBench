# WHY: Analyze EXECUTE pass 1 only; no networks are run and no weights are fitted.
import numpy as np,json
p=np.load("/work/pass_1.npz")
print("saved keys",p.files)
s=p["source__state"]; h=p["answer__state"]
y=p["source__outputs"]; yh=p["answer__outputs"]
err=np.abs(yh-y)
print("max error",err.max())
print("per-output max",err.max(axis=(0,1)))
print("per-sequence max",err.max(axis=(1,2)))
print("RMS",np.sqrt(np.mean((yh-y)**2)))
print("steps exceeding 1e-4",np.count_nonzero(np.max(err,axis=2)>1e-4))
m=json.load(open("/work/design.json"))
scale=np.load("/work/normalized.npz")["s"]
for old,new in m["automaton"].items():
    assert np.array_equal(h[:,:,new],s[:,:,int(old)]/scale[int(old)])
print("automaton states: exact equality")
for label,bits,pulse,oldcount,oldpulse in [
    ("first",m["bits1"],m["pulse1"],23,41),
    ("second",m["bits2"],m["pulse2"],46,8)]:
    decoded=h[:,:,bits] @ (2.**np.arange(len(bits)))
    print(label,"counter max discrepancy",np.max(np.abs(decoded-s[:,:,oldcount]/scale[oldcount])),
          "pulse max discrepancy",np.max(np.abs(h[:,:,pulse]-s[:,:,oldpulse]/scale[oldpulse])),
          "pulse counts per sequence",h[:,:,pulse].sum(axis=1))
print("discrete hidden values",np.unique(h[:,:,:39]))
