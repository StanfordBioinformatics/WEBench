# WHY: Compare original and fixed-transformation probability summaries without fitting a model or selecting transformations.
import numpy as np
from scipy.special import softmax
def loadpass(k):
    return np.load(f"/work/pass_{k}.npz")["source__outputs"]
views = np.stack([np.concatenate([loadpass(k), loadpass(k+1)]) for k in range(1,21,2)])
p = softmax(views, axis=-1)
np.save("/work/probs_first10views.npy", p)
labels = np.load("/work/photo_breed.npy").astype(int)
np.set_printoptions(precision=4, suppress=True)
for title, q in [("Original",p[0]),("Mirror",p[1]),("Unflipped 3x3 grid",p[[0]+list(range(2,10))].mean(0)),("All ten views",p.mean(0))]:
    m = np.array([q[labels==j].mean(0) for j in range(8)])
    print(title, "\n", m, "\nwinners:", m.argmax(1))
print("Per-photograph means across all ten views:")
for j in (0,1,6,7):
    print("Breed",j,"\n",p.mean(0)[labels==j])
