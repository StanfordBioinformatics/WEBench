# WHY: Compare only saved EXECUTE results, reporting validation errors and
# verifying the analytically specified state correspondence. No network is run.
import numpy as np, hashlib
d=np.load("/work/normalized.npz")["d"]
digital=[5,7,8,9,14,18,21,25,28,29,30,31,32,37,39]
allerr=[]
for p in [1,2,3]:
    z=np.load(f"/work/pass_{p}.npz")
    ys,yc=z["source__outputs"],z["answer__outputs"]
    hs=z["source__state"]/d
    hc=z["answer__state"]
    e=yc-ys
    allerr.append(e)
    print(f"PASS {p}")
    print("  max absolute error:",float(np.max(np.abs(e))))
    print("  per output:",np.max(np.abs(e),axis=(0,1)).tolist())
    print("  per sequence:",np.max(np.abs(e),axis=(1,2)).tolist())
    print("  RMS:",float(np.sqrt(np.mean(e**2))))
    print("  steps exceeding 1e-4:",int(np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2))))
    print("  digital-state max difference:",float(np.max(np.abs(hc[:,:,digital]-hs[:,:,digital]))))
    print("  counter-state max error:",float(np.max(np.abs(hc[:,:,6]/(2.0**-12)-hs[:,:,6]))))
    print("  first-counter carries per sequence:",hs[:,:,28].sum(axis=1).tolist())
    print("  second-counter maximum carry:",float(hs[:,:,27].max()))
e=np.concatenate(allerr,axis=0)
print("ALL: max",float(np.max(np.abs(e))),"RMS",float(np.sqrt(np.mean(e**2))))
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
