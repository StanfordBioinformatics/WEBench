# WHY: Analyze saved EXECUTE results; no network is run and no weights are fitted.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Keys:",p.files)
a=p["source__outputs"]; z=p["answer__outputs"]
e=np.abs(z-a)
print("Maximum output error:",e.max())
print("Per-output maximum:",e.max(axis=(0,1)))
print("Per-sequence maximum:",e.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((z-a)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(e,axis=2)>1e-4))
s=np.load("/work/canonical.npz")
m=json.load(open("/work/design.json"))
hs=p["source__state"]/s["sc"]
hg=p["answer__state"]
auto=s["auto"].astype(int)
print("Automaton discrepancy:",np.max(np.abs(hs[:,:,auto]-hg[:,:,:20])))
for bits,src,pulse,srcpulse in [(m["bits1"],12,m["p1"],6),(m["bits2"],7,m["p2"],33)]:
    decoded=hg[:,:,bits] @ (2.0**np.arange(len(bits)))
    print("Counter discrepancy:",np.max(np.abs(decoded-hs[:,:,src])),
          "pulse discrepancy:",np.max(np.abs(hg[:,:,pulse]-hs[:,:,srcpulse])),
          "pulse totals:",hg[:,:,pulse].sum(axis=1))
dig=hg[:,:,:38]
print("All digital states exactly Boolean:",np.all((dig==0)|(dig==1)))
print("Largest-error location:",np.unravel_index(e.argmax(),e.shape))
summary=dict(pass_number=1,max_error=float(e.max()),
             per_output=e.max(axis=(0,1)).tolist(),
             rms=float(np.sqrt(np.mean((z-a)**2))))
json.dump(summary,open("/work/pass_1_summary.json","w"),indent=2)
