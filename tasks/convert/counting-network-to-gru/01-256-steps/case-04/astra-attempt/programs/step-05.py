# WHY: Compare outputs and states already returned by EXECUTE; no network is run or fitted.
import numpy as np, json
P=np.load("/work/pass_1.npz")
M=json.load(open("/work/design.json"))
D=np.load("/work/canonical.npz")
print("Saved arrays:",P.files)
e=np.abs(P["answer__outputs"]-P["source__outputs"])
print("Maximum output error:",e.max())
print("Per-output maxima:",e.max(axis=(0,1)))
print("Per-sequence maxima:",e.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(e**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(e>1e-4,axis=2)))
a=P["answer__state"]
s=P["source__state"]/D["s"][None,None,:]
auto=M["auto"]
print("Automaton state maximum error:",np.max(np.abs(a[:,:,:20]-s[:,:,auto])))
print("Primary pulse maximum error:",np.max(np.abs(a[:,:,M["pulse"]]-s[:,:,6])))
print("Decoded counter maximum error:",
      np.max(np.abs(a[:,:,M["count"]]/M["counter_scale"]-s[:,:,12])))
print("Secondary pulse maximum:",np.max(s[:,:,33]))
print("Primary pulse counts per sequence:",np.sum(s[:,:,6],axis=1))
