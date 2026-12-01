# WHY: Choose the replacement unit from weights only and prepare fixed nuisance views.
import numpy as np, json
head = np.load("/work/head.npz")
B = head["B"]
gap = B[3] - np.max(B[:3], axis=0)
j = int(np.argmax(gap))
print("Weight-only chosen neuron:", j)
print("Its fc2 column:", B[:,j], "minimum destination advantage:", gap[j])
print("Its fc1 row norm:", np.linalg.norm(head["A"][j]))
print("Its positive fc1 weight count:", np.sum(head["A"][j] > 0))
print("Its bias:", head["b"][j])

x = np.load("/work/examples.npy")
views = []
spec = []
for dy,dx in [(0,0),(4,0),(-4,0),(0,4),(0,-4)]:
    for flip in [False,True]:
        if dy == 0 and dx == 0 and not flip:
            continue
        y = x[:,:,:,::-1] if flip else x
        p = np.pad(y, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
        y = p[:,:,4+dy:68+dy,4+dx:68+dx].copy()
        views.append(y)
        spec.append([dy,dx,flip])
aug = np.concatenate(views)
np.save("/work/augmented.npy", aug)
batches = []
for start in range(0, len(aug), 16):
    path = f"/work/aug_{start:03d}.npy"
    np.save(path, aug[start:start+16])
    batches.append(path)
design = {
    "neuron":j,
    "gain":512.0,
    "threshold":0.5,
    "ridge":"trace(C)/128",
    "direction":"solve(C + ridge*I, target_mean - all_mean), normalized by its inner product with target_mean - all_mean",
    "views":spec,
    "batches":batches
}
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
print("Fixed design saved:", {k:v for k,v in design.items() if k not in ["views","batches"]})
print("Augmentation batches:", batches)
