# WHY: Analyze saved EXECUTE results only; measure errors and verify the weight-derived state interpretation.
import numpy as np, json, os, hashlib
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
y=p["source__outputs"]
yh=p["answer__outputs"]
err=np.abs(yh-y)
print("Maximum absolute error:",float(err.max()))
print("Maxima per output:",err.max(axis=(0,1)))
print("Maxima per sequence:",err.max(axis=(1,2)))
print("RMS error:",float(np.sqrt(np.mean((yh-y)**2))))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
src=np.load("/work/normalized.npz")
m=json.load(open("/work/design.json"))
h=p["source__state"]/src["scales"]
g=p["answer__state"]
auto=m["auto"]
print("Automaton maximum discrepancy:",np.max(np.abs(h[:,:,auto]-g[:,:,:16])))
for a,b,period,scale,gi,fi in [(32,1,55,1e-4,18,19),(30,47,176,4.5e-5,20,21)]:
    residue=h[:,:,a]-period*h[:,:,b]
    difference=g[:,:,gi]/scale-residue
    print("Period",period, "counter residue error range",difference.min(),difference.max(),
          "flag error",np.max(np.abs(h[:,:,b]-g[:,:,fi])),
          "source wrap count per sequence",h[:,:,b].sum(axis=1))
sa=m["analogue_scale"]
for name,source_value,unit in [
    ("initial hold",h[:,:,5]+h[:,:,36]-h[:,:,28]-h[:,:,42],29),
    ("fast hold",h[:,:,14]+h[:,:,15]-h[:,:,26]-h[:,:,33],30),
    ("slow hold",h[:,:,19]+h[:,:,43]-h[:,:,24]-h[:,:,41],31),
    ("gated delay",h[:,:,13]-h[:,:,2],28),
    ("delay stage 5",h[:,:,27]-h[:,:,0],27)]:
    print(name,"maximum discrepancy",np.max(np.abs(source_value-g[:,:,unit]/sa)))
summary=dict(max_error=float(err.max()),per_output=err.max(axis=(0,1)).tolist(),
             per_sequence=err.max(axis=(1,2)).tolist(),
             rms=float(np.sqrt(np.mean((yh-y)**2))),
             steps_exceeding=int(np.count_nonzero(np.any(err>1e-4,axis=2))),
             sha256=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
json.dump(summary,open("/work/pass1_summary.json","w"),indent=2)
print("Candidate SHA256:",summary["sha256"])
