# WHY: Correct the weight-only correlation normalization and repeat the initialization-offset check.
import numpy as np, time, os
from scipy.signal import correlate
D=np.load("/work/source_weights.npz"); C=D["W3"]
if os.path.exists("/work/init_match.npz"): os.remove("/work/init_match.npz")
seeds=list(range(64))+[100,101,123,1234,1337,2023,2024,2025,2026,3407,12345,54321,31415,314159,271828,6401]
template=np.zeros_like(C)
template[:,[4,10]]=C[:,[4,10]]-C[:,[4,10]].mean()
template=template.ravel()
den=np.linalg.norm(template)*np.sqrt(640/48)
t=time.time(); tops=[]
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=1050000,dtype=np.uint32)
    vals=(r&0xffffff).astype(float)/2**25-.25
    scores=correlate(vals,template,mode="valid",method="fft")/den
    offset=int(np.argmax(scores)); score=float(scores[offset])
    tops.append((score,seed,offset))
    if score>.6:
        print("strong",tops[-1])
        np.savez("/work/init_match.npz",seed=seed,offset=offset)
        break
print("top matches",sorted(tops,reverse=True)[:12],"time",time.time()-t)
