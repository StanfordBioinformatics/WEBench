# WHY: Summarize the two EXECUTE comparisons for the unchanged candidate.
import numpy as np, json
M=json.load(open("/work/design.json"))
D=np.load("/work/canonical.npz")
errors=[]
for number in (1,2):
    P=np.load(f"/work/pass_{number}.npz")
    errors.append(P["answer__outputs"]-P["source__outputs"])
    a=P["answer__state"]
    s=P["source__state"]/D["s"][None,None,:]
    print("Pass",number,
          "automaton error",np.max(np.abs(a[:,:,:20]-s[:,:,M["auto"]])),
          "pulse error",np.max(np.abs(a[:,:,M["pulse"]]-s[:,:,6])))
e=np.abs(np.concatenate(errors,axis=0))
report=dict(maximum=float(e.max()),
            per_output=e.max(axis=(0,1)).tolist(),
            per_sequence=e.max(axis=(1,2)).tolist(),
            rms=float(np.sqrt(np.mean(e**2))),
            violating_steps=int(np.count_nonzero(np.any(e>1e-4,axis=2))),
            tested_sequences=16,horizon=256)
print(json.dumps(report,indent=2))
with open("/work/verification.json","w") as f: json.dump(report,f,indent=2)
