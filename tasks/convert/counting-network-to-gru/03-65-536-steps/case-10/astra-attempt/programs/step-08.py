# WHY: Analyze EXECUTE pass 1 only; no network execution or weight fitting.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Returned keys:",p.files)
ys=p["source__outputs"]; yg=p["answer__outputs"]
hs=p["source__state"]; hg=p["answer__state"]
err=np.abs(yg-ys)
print("Max error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
meta=json.load(open("/work/gru_design.json")); idx=meta["indices"]
scales=np.load("/work/normalized_source.npz")["scales"]
norm=hs/scales
fsm=json.load(open("/work/structure.json"))["fsm"]
print("FSM max mismatch:",max(np.max(np.abs(hg[:,:,idx[f"fsm_{s}"]]-norm[:,:,s])) for s in fsm))
print("Pulse25 mismatch:",np.max(np.abs(hg[:,:,idx["pulse25"]]-norm[:,:,41])))
print("Pulse243 mismatch:",np.max(np.abs(hg[:,:,idx["pulse243"]]-norm[:,:,7])))
print("Source pulse counts (p,q) per sequence:",
      np.stack([norm[:,:,41].sum(axis=1),norm[:,:,7].sum(axis=1)],axis=1))

# Decode only states returned by EXECUTE, to check the static digit encoding.
lookup={(0,0,0):0,(1,0,0):1,(1,1,0):2,(1,1,1):3,(0,1,1):4}
count25=np.zeros(hg.shape[:2])
for digit in range(2):
    bits=hg[:,:,[idx[f"five_{digit}_{j}"] for j in range(3)]]
    decoded=np.full(bits.shape[:2],np.nan)
    for code,value in lookup.items():
        decoded[np.all(bits==np.array(code),axis=-1)]=value
    assert np.all(np.isfinite(decoded))
    count25+=(5**digit)*decoded
count243=np.zeros(hg.shape[:2])
for digit in range(5):
    a=hg[:,:,idx[f"three_{digit}_0"]]
    b=hg[:,:,idx[f"three_{digit}_1"]]
    assert np.all((a+b<=1)&((a==0)|(a==1))&((b==0)|(b==1)))
    count243+=(3**digit)*(a+2*b)
print("Decoded counter25 mismatch:",
      np.max(np.abs(count25-np.mod(norm[:,:,46],25))))
print("Decoded counter243 mismatch:",
      np.max(np.abs(count243-np.mod(norm[:,:,30],243))))
print("Largest tested second-counter count:",norm[:,:,30].max())
