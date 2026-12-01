# WHY: Search initialization offsets by correlating weight entries with random initialization sequences.
import numpy as np, time
from scipy.signal import correlate
D=np.load("/work/source_weights.npz"); C=D["W3"]
seeds=list(range(32))+[42,43,44,100,101,123,1234,1337,2023,2024,2025,2026,3407,12345,54321,31415,314159,271828,6401]
t=time.time()
template=np.zeros_like(C); template[:,[4,10]]=C[:,[4,10]]
template-=np.where(template!=0,C[:,[4,10]].mean(),0)
template=template.ravel()
den=np.linalg.norm(template)/np.sqrt(48)
tops=[]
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
# Inspect the most promising previously tested seeds at the standard offset.
for score,seed in np.load("/work/seed_search_top.npy"):
    seed=int(seed)
    r=np.random.RandomState(seed).randint(0,2**32,size=41296,dtype=np.uint32)
    init=((r[36176:]&0xffffff).astype(float)/2**25-.25).reshape(320,16)
    print("seed",seed,"full corr",np.corrcoef(C.ravel(),init.ravel())[0,1],
          "col corrs",np.round([np.corrcoef(C[:,j],init[:,j])[0,1] for j in range(16)],2))
