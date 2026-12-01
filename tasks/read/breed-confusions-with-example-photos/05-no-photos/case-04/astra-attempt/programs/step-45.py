# WHY: Summarize fixed probes and create predetermined background-crossed controls.
# No rendering parameter is optimized against network behavior.
import numpy as np
from scipy.special import softmax
from pathlib import Path
np.set_printoptions(precision=3,suppress=True,linewidth=155)
L=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"].reshape(-1,8)
                  for i in range(1,41)]).reshape(80,8,8)
P=softmax(L,axis=-1)
np.save("/work/logits_original.npy",L)
print("Original-set mean probabilities:\n",P.mean(0))
print("Original-set mean logits:\n",L.mean(0))
M=np.load("/work/law_mappings.npy")
for title,A in [("mean-softmax comparison",np.log(np.maximum(P.mean(0),1e-12))),
                ("mean-logit comparison",L.mean(0))]:
    scores=A[np.arange(8)[None,:],M].sum(1)
    print(title)
    for k in np.argsort(scores)[-6:][::-1]:
        print(M[k], round(float(scores[k]),4))
for g in range(5):
    A=np.log(np.maximum(P[g*16:(g+1)*16].mean(0),1e-12))
    scores=A[np.arange(8)[None,:],M].sum(1)
    print("Framing group",g,"leading mapping",M[scores.argmax()])

src=Path("/work/render.py").read_text()
cross=[]
meta=[]
for offset in (1,2):
    ns={}
    code=src.replace("bgtype=n%4", f"bgtype=(n+{offset})%4")
    exec(compile(code,f"background_offset_{offset}","exec"),ns)
    for n in range(8):
        for j in range(8):
            cross.append(ns["render"](j,n).astype(np.float32))
            meta.append((offset,n,j))
cross=np.stack(cross)
for b in range(8):
    np.save(f"/work/cross_{b:02d}.npy",cross[b*16:(b+1)*16])
np.save("/work/cross_metadata.npy",np.array(meta))
print("Prepared crossed controls:",cross.shape)
