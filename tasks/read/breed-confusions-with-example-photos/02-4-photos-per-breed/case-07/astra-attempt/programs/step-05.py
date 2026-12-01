# WHY: Summarize returned logits and prepare predetermined mirrored views; no network evaluation or fitting occurs here.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
parts=[]
for k in (1,2):
    z=np.load(f"/work/pass_{k}.npz")
    print(f"pass {k} keys:",z.files)
    parts.append(z["source__outputs"])
logits=np.concatenate(parts)
p=softmax(logits,axis=1)
np.save("/work/original_logits.npy",logits)
np.save("/work/original_probabilities.npy",p)
print("Per-photograph probabilities:")
print(p)
print("Breed mean probabilities:")
print(p.reshape(8,4,8).mean(axis=1))
print("Mean-probability winners:",p.reshape(8,4,8).mean(axis=1).argmax(axis=1))
photos=np.load("/work/photos.npy")
np.save("/work/flip_00_15.npy",photos[:16,:,:,::-1].copy())
np.save("/work/flip_16_31.npy",photos[16:,:,:,::-1].copy())
A=np.asarray(W["fc2_w"])
print("Output weight norms:",np.linalg.norm(A,axis=1))
print("Output biases:",W["fc2_b"])
print("Output weight cosine similarities:")
print((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
