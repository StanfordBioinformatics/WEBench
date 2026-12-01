# WHY: Summarize already-returned EXECUTE outputs by the fixed diagnostic factors; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for n in range(1,9):
    f=np.load(f"/work/pass_{n}.npz")
    print("pass",n,"keys",f.files) if n==1 else None
    k=next(k for k in f.files if "outputs" in k)
    outs.append(np.asarray(f[k]).reshape(-1,8))
L=np.concatenate(outs).reshape(2,8,8,8)
M=np.load("/work/diagnostic_meta.npz")
print("Mean logits by palette (averaging the eight fixed textures and two realizations)")
for name,row in zip(M["palette_names"],L.mean(axis=(0,2))):
    print(name,row)
print("Mean logits by texture (averaging palettes and realizations)")
for name,row in zip(M["texture_names"],L.mean(axis=(0,1))):
    print(name,row)
print("Pairwise logit contrasts by palette and texture, averaged over realizations")
for a,b in [(0,1),(3,5),(2,7),(4,6),(2,4),(6,7)]:
    print(f"unit {a} minus {b}\n", (L[:,:,:,a]-L[:,:,:,b]).mean(axis=0))
np.save("/work/diagnostic_logits.npy",L)
# Additional output-head comparisons use weights only.
V=np.asarray(W["fc2_w"])
H=V@np.asarray(W["fc1_w"])
for name,x in [("fc2",V),("composed_head",H)]:
    for ids in [[0,1,3,5],[2,4,6,7]]:
        z=x[ids]-x[ids].mean(axis=0)
        sim=z@z.T/np.outer(np.linalg.norm(z,axis=1),np.linalg.norm(z,axis=1))
        print(name,ids,"within-group centered cosine\n",sim)
