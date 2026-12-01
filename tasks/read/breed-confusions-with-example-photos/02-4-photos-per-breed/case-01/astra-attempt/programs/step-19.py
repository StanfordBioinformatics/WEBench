# WHY: Analyze measured outputs only; compare fixed views and retain photo-level grouping.
import numpy as np
from scipy.special import softmax
import json

p = np.stack([
    softmax(np.concatenate([
        np.load(f"/work/pass_{2*v+1}.npz")["source__outputs"],
        np.load(f"/work/pass_{2*v+2}.npz")["source__outputs"]
    ]),axis=1) for v in range(8)
])
labels=np.load("/work/photo_labels.npy").astype(int)
bm=np.stack([p[:,labels==j,:].mean(axis=1) for j in range(8)],axis=1)
names=[r["name"] for r in json.load(open("/work/view_manifest.json")) if r["half"]==0]
np.set_printoptions(precision=4,suppress=True)
print("Equal-view breed means:\n",bm.mean(axis=0))
print("Top units:",bm.mean(axis=0).argmax(axis=1))
for v in range(8):
    print(names[v], "tops",bm[v].argmax(axis=1).tolist(),
          "breed 0 cat scores",bm[v,0,[0,1,3,5]],
          "breed 5 cat scores",bm[v,5,[0,1,3,5]],
          "breed 7 scores",bm[v,7])
np.save("/work/probabilities_views_00_07.npy",p)
