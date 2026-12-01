# WHY: Summarize completed probe measurements and encode the stated, manually inferred cycle map.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def load(p):
    z=np.load(f"/work/pass_{p}.npz")
    return z["source__outputs"]
grid=np.concatenate([load(p) for p in [9,10,11,12,18,19,20,21]]).reshape(2,8,8,8)
print("Texture-grid mean logits over the two fixed realizations:")
meta=json.load(open("/work/texture_grid/manifest.json"))
for t in range(8):
    print(meta[t*8]["texture"])
    for c in range(8):
        q=grid[:,t,c].mean(0)
        order=np.argsort(q)[::-1][:3]
        print(" ",meta[c]["palette"],list(zip(order.tolist(),np.round(q[order],3).tolist())))
paired=np.concatenate([load(p) for p in [13,14,15,16,17,22,23,24]]).reshape(2,4,8,2,8)
for view in range(2):
    d=paired[view,:,:,0]-paired[view,:,:,1]
    d-=d.mean(-1,keepdims=True)
    print("View",view,"mean centered cat-minus-dog logits:",d.mean((0,1)))
    print("Per coat:\n",d.mean(0))
f=np.array([5,0,4,1,6,3,7,2],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Provisional row maxima:",f.tolist())
print("Weights remain unchanged:",
      all(np.array_equal(np.asarray(W[k]),np.load("/work/weights_copy.npz")[k]) for k in W))
