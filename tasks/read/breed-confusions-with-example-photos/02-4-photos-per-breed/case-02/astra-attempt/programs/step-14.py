# WHY: Summarize measured outputs and compare weight-row geometry for supporting evidence.
import numpy as np
from scipy.special import softmax
z = np.stack([
    np.concatenate([np.load(f"/work/pass_{2*v+b+1}.npz")["source__outputs"]
                    for b in range(2)])
    for v in range(5)
])
p = softmax(z, axis=-1).reshape(5,8,4,8)
print("Mean probabilities, five views, equal weight per original photo:")
print(np.round(p.mean((0,2)),4))
print("Top units by view:", p.mean(2).argmax(-1))
print("Per-photo view means:")
for j in range(8):
    print(j, np.round(p[:,j].mean(0),3))
F = np.asarray(W["fc2_w"])
C = F-F.mean(0)
C = C/np.linalg.norm(C,axis=1,keepdims=True)
print("Centered fc2 row cosine similarities:")
print(np.round(C @ C.T,3))
print("fc2 biases:",np.round(W["fc2_b"],4))
print("fc2 row norms:",np.round(np.linalg.norm(F,axis=1),3))
