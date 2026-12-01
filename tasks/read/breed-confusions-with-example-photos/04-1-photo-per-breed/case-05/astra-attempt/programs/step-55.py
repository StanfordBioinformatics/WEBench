# WHY: Aggregate already-returned logits for descriptive evidence only.
# No network evaluation, regression, or optimization is performed.
import numpy as np

P = []
for i in range(1,51):
    z = np.load(f"/work/pass_{i}.npz")["source__outputs"].astype(np.float64)
    e = np.exp(z-z.max(axis=-1,keepdims=True))
    P.append((e/e.sum(axis=-1,keepdims=True)).reshape(2,8,8))
P = np.stack(P)

groups = {
    "Original and reflection": [1],
    "56-pixel crops": list(range(2,7)),
    "48-pixel crops": list(range(7,12)),
    "40-pixel crops": list(range(12,17)),
    "Small translations": list(range(17,25)),
    "First lighting panel": list(range(25,33)),
    "Rotations": list(range(33,37)),
    "Zoom out": [37,38],
    "Aspect changes": list(range(39,43)),
    "Blur": [43,44],
    "White balance": [45,46],
    "Stronger gamma": [47,48],
    "Small noise": [49,50],
}
summaries = {}
for name, ids in groups.items():
    avg = P[np.array(ids)-1].mean(axis=(0,1))
    summaries[name] = avg
    print(name)
    for j in range(8):
        order=np.argsort(-avg[j])[:3]
        print(j, [(int(u),round(float(avg[j,u]),4)) for u in order])

print("\nDescriptive all-view mean (not independent-photo evidence):")
print(np.round(P.mean(axis=(0,1)),4))
print("Weight-only effective head row norms:",
      np.round(np.linalg.norm(np.asarray(W["fc2_w"]) @ np.asarray(W["fc1_w"]),
                              axis=1),4))
np.savez("/work/evidence_summary.npz", probabilities=P,
         group_names=np.array(list(summaries)),
         group_means=np.stack(list(summaries.values())))
