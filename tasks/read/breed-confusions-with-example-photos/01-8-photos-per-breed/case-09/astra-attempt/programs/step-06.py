# WHY: Summarize EXECUTE logits by breed, estimate sampling variability, and prepare fixed horizontal flips.
import numpy as np
from scipy.special import softmax
names = ["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
out = []
for k in range(1,5):
    z = np.load(f"/work/pass_{k}.npz")
    print(f"Pass {k} keys:", z.files)
    out.append(z["source__outputs"])
logits = np.concatenate(out)
prob = softmax(logits.astype(np.float64), axis=1)
labels = np.load("/work/photo_labels.npy")
np.save("/work/original_logits.npy", logits)
np.save("/work/original_probabilities.npy", prob)
rng = np.random.default_rng(1701)
np.set_printoptions(precision=4, suppress=True)
means = []
for j,name in enumerate(names):
    q = prob[labels==j]
    m = q.mean(axis=0)
    means.append(m)
    boot = q[rng.integers(0,len(q),size=(20000,len(q)))].mean(axis=1)
    wins = np.bincount(boot.argmax(axis=1),minlength=8)/len(boot)
    order = np.argsort(m)[::-1]
    print(f"\n{j}: {name}; mean = {m}")
    print("Bootstrap winner frequencies:", wins)
    print("Per-photo probabilities at top two units",order[:2].tolist(),":",q[:,order[:2]])
np.save("/work/original_means.npy", np.array(means))
photos = np.load("/work/original_photos.npy")
for k in range(4):
    np.save(f"/work/flip_{k}.npy", photos[16*k:16*(k+1),:,:,::-1].copy())
