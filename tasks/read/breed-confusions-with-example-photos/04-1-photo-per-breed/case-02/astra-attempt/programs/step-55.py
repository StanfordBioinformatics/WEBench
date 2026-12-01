# WHY: Compute descriptive statistics from saved EXECUTE outputs and
# weight-only contrast energies; no behavioral regression or optimization.
import numpy as np
from scipy.special import softmax
z=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"].reshape(2,8,8)
                  for i in range(2,50)],axis=0)
families={
    "full-frame shifts":slice(0,16),
    "60/56-pixel crops":slice(16,36),
    "48/40-pixel crops":slice(36,56),
    "photometric":slice(56,72),
    "reduced views":slice(72,88),
    "aspect changes":slice(88,96)}
for name,sl in families.items():
    q=softmax(z[sl],axis=-1).mean(axis=0)
    print(name,"argmax",q.argmax(axis=1))
    print(np.round(q,3))
print("Warm/cool probabilities:")
print(np.round(softmax(np.load("/work/pass_50.npz")["source__outputs"],
                       axis=-1).reshape(2,8,8),3))
np.save("/work/all_augmentation_logits.npy",z)

# These orthonormal contrasts describe the geometry, not predictions on inputs.
basis=np.array([[1,-1,0,0],[0,0,1,-1],[1,1,-1,-1]],float)
basis[:2]/=np.sqrt(2)
basis[2]/=2
for name,a in [("fc2",np.asarray(W["fc2_w"])),
               ("fc2@fc1",np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"]))]:
    for quad in [[0,3,5,6],[1,4,2,7]]:
        t=a[quad]
        t=t-t.mean(axis=0,keepdims=True)
        u,s,vh=np.linalg.svd(t,full_matrices=False)
        print(name,quad,"squared singular values",np.round(s*s,4))
        print("leading class direction",np.round(u[:,0],3))
        print("contrast Gram:\n",np.round((basis@t)@(basis@t).T,4))
