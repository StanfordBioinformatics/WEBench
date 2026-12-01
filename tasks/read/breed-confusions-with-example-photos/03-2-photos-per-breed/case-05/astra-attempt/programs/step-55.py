# WHY: Summarize all measured outputs and save direct, unfitted probability averages as the answer.
import numpy as np, json
from scipy.special import softmax

manifest = json.load(open("/work/views.json"))
logits = np.stack([
    np.load(f"/work/pass_{k}.npz")["source__outputs"].astype(np.float64)
    for k in range(1,51)
])
p = softmax(logits, axis=-1)
labels = np.load("/work/photo_breed.npy")
names = ["Birman","Chihuahua","Japanese Chin","Persian",
         "Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]

def breed_means(indices):
    q = p[indices].mean(axis=0)
    return np.stack([q[labels == j].mean(axis=0) for j in range(8)])

np.set_printoptions(precision=4, suppress=True)
families = ["original","shift","crop56","crop48","lighting","shrink"]
for family in families:
    indices = [i for i,m in enumerate(manifest) if m["family"] == family]
    q = breed_means(indices)
    print(f"\n{family}: top units {q.argmax(axis=1).tolist()}")
    print(q)

# These families retain the entire photograph at its native spatial scale.
primary = [i for i,m in enumerate(manifest)
           if m["family"] in {"original","shift","lighting"}]
S = np.asarray(breed_means(primary), dtype=np.float64)
np.savez("/work/answer.npz", S=S)
np.savez("/work/measurement_summary.npz",
         logits=logits, probabilities=p, primary_passes=np.array(primary)+1)
print("\nPrimary passes:", (np.array(primary)+1).tolist())
print("Submitted S:\n",S)
for j,name in enumerate(names):
    order = np.argsort(-S[j])
    print(f"{j}: {name}: unit {order[0]}, score {S[j,order[0]]:.4f}; "
          f"runner-up {order[1]}, score {S[j,order[1]]:.4f}")
assert S.shape == (8,8) and S.dtype == np.float64
assert np.isfinite(S).all() and (S >= 0).all() and (S.sum(axis=1) > 0).all()
