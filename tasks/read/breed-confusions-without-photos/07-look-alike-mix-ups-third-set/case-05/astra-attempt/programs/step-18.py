# WHY: Summarize saved EXECUTE outputs and controlled contrasts; no network is run and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def out(p):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",z.files)
    k=next(k for k in z.files if "outputs" in k)
    return z[k].reshape(16,8)
# Recorded mapping between passes and prebuilt blocks.
pass_blocks={1:0,2:1,3:2,4:3,5:4,6:32,7:33,8:34,9:35,10:5,11:6,12:7}
import json
with open("/work/pass_blocks.json","w") as f: json.dump(pass_blocks,f)
L=np.concatenate([out(p) for p in [1,2,3,4,5,10,11,12]]).reshape(16,8,8)
print("Mean probabilities on the first 16 fixed variants (rows are proxy breeds)")
print(softmax(L,axis=2).mean(axis=0))
print("Mean logits")
print(L.mean(axis=0))
for a,b in [(0,1),(3,4),(2,7),(5,6)]:
    print("Pair",a,b,"mean margin for each proxy:",np.round((L[:,:,a]-L[:,:,b]).mean(0),3))
    d=(L[:,a,a]-L[:,a,b])-(L[:,b,a]-L[:,b,b])
    print("  proxy contrast by variant",np.round(d,3))
    print("  contrast mean",round(d.mean(),3),"std",round(d.std(),3))
    for bg in range(4):
        print("  palette/background index",bg,"contrast",round(d[np.arange(16)%4==bg].mean(),3))
G=np.stack([out(p) for p in [6,7,8,9]]).reshape(4,4,4,8)
m=G[:,:,:,0]-G[:,:,:,1]
print("Dog geometry: unit-0 minus unit-1 margin, averaged over background")
print(m.mean(axis=2))
print("Dog geometry: long minus short ear margin, by blaze and background")
print(m[-1]-m[0])
