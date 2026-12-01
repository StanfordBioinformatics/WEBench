# WHY: Compare direct probability summaries across the fixed transformation families.
import numpy as np, json
from scipy.special import softmax
manifest = json.load(open("/work/views.json"))
p = np.stack([softmax(np.load(f"/work/pass_{k}.npz")["source__outputs"].astype(np.float64),axis=-1)
              for k in range(1,29)])
np.set_printoptions(precision=3,suppress=True)
for family in ["original","shift","crop56"]:
    idx = [i for i in range(28) if manifest[i]["family"]==family]
    q = p[idx].reshape(len(idx),8,2,8).mean(axis=(0,2))
    print(family,"breed means:\n",q,"\ntop units:",q.argmax(axis=1))
print("All 28 views, breed means:\n",p.reshape(28,8,2,8).mean(axis=(0,2)))
