# WHY: Summarize measured logits and inspect weight-only relationships within the two quads.
import numpy as np
from scipy.special import softmax

print("Saved keys:", np.load("/work/pass_2.npz").files)
def outputs(k):
    a = np.load(f"/work/pass_{k}.npz")
    key = next(n for n in a.files if "outputs" in n)
    return np.asarray(a[key]).reshape(-1,8,8)

z = np.concatenate([outputs(k) for k in range(2,11)], axis=0)
p = softmax(z,axis=-1)
np.save("/work/shift_probabilities.npy", p)
np.set_printoptions(precision=4,suppress=True,linewidth=140)
print("Mean probabilities, originals/flips/shifts:\n", p.mean(axis=0))
print("Winners per breed:", p.mean(axis=0).argmax(axis=1))
print("Individual-view winner counts:\n",
      np.stack([np.bincount(z[:,j].argmax(axis=1),minlength=8) for j in range(8)]))
print("Unflipped means:\n", p[::2].mean(axis=0))
print("Flipped means:\n", p[1::2].mean(axis=0))

for name, ix in [("cats",[0,3,5,6]),("dogs",[1,2,4,7])]:
    a = np.asarray(W["fc2_w"])[ix]
    a = a-a.mean(axis=0)
    for label, m in [("fc2",a),("fc2@fc1",a @ np.asarray(W["fc1_w"]))]:
        n = m/np.linalg.norm(m,axis=1,keepdims=True)
        print(name, ix, label, "within-quad centered cosines:\n", n@n.T)
        print("Squared distances:\n", ((m[:,None]-m[None,:])**2).sum(axis=-1))
