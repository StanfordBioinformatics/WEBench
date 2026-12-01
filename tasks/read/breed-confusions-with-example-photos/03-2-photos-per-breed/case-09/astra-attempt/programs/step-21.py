# WHY: Summarize measured probabilities and compare output-weight geometry without computing any network activations.
import numpy as np
from scipy.special import softmax
z=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,19)])
p=softmax(z,axis=-1)
np.set_printoptions(precision=3,suppress=True)
print("Mean probabilities per photograph across 18 views:")
print(p.mean(axis=0))
print("Mean probabilities per breed:")
print(p.reshape(18,8,2,8).mean(axis=(0,2)))
print("Unit 1 minus unit 7 logits: min/mean/max per photograph")
print(np.stack([(z[:,:,1]-z[:,:,7]).min(0),(z[:,:,1]-z[:,:,7]).mean(0),(z[:,:,1]-z[:,:,7]).max(0)],axis=1))
v=np.asarray(W["fc2_w"])
norm=np.linalg.norm(v,axis=1)
print("fc2 biases:",np.asarray(W["fc2_b"]))
print("fc2 row norms:",norm)
print("fc2 row cosine similarities:")
print((v@v.T)/(norm[:,None]*norm[None,:]))
d=v[1]-v[7]
print("Unit 1 minus 7 head coefficients: min/max, positive count:",
      float(d.min()),float(d.max()),int((d>0).sum()))
