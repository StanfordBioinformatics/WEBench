# WHY: Search seed/offset combinations against retained W3 weights only.
import numpy as np, time
from scipy.signal import correlate
D=np.load("/work/source_weights.npz"); C=D["W3"]
template=np.zeros_like(C); template[:,[4,10]]=C[:,[4,10]]-C[:,[4,10]].mean()
template=template.ravel()
den=np.linalg.norm(template)*np.sqrt(640/48)
t=time.time(); top=[]
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=70000,dtype=np.uint32)
    vals=(r&0xffffff).astype(float)/2**25-.25
    scores=correlate(vals,template,mode="valid",method="fft")/den
    offset=int(np.argmax(scores)); score=float(scores[offset])
    if len(top)<8 or score>top[-1][0]:
        top.append((score,seed,offset)); top=sorted(top,reverse=True)[:8]
    if score>.7:
        print("strong match",score,seed,offset)
        np.savez("/work/init_match.npz",seed=seed,offset=offset)
        break
print("best",top,"seconds",time.time()-t)
