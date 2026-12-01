# WHY: Descriptive analysis of EXECUTE results, with no fitted parameters or network computation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=155)
L=np.stack([np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                            for k in (2*v+1,2*v+2)]) for v in range(10)])
P=softmax(L,axis=-1)
photo_mean=P.mean(axis=0)
breed_mean=photo_mean.reshape(8,4,8).mean(axis=1)
np.save("/work/probabilities_10views.npy",P)
print("Equal-view breed means:\n",breed_mean)
print("Winners:",breed_mean.argmax(axis=1))
print("Per-view winners (rows=views):\n",P.reshape(10,8,4,8).mean(axis=2).argmax(axis=2))
print("Original-orientation average:\n",P[::2].mean(axis=0).reshape(8,4,8).mean(axis=1))
print("Mirrored-orientation average:\n",P[1::2].mean(axis=0).reshape(8,4,8).mean(axis=1))
for breed,a,b in [(0,3,0),(1,0,4),(2,7,2),(3,4,3),(5,5,6),(6,6,5),(7,2,7)]:
    q=photo_mean[4*breed:4*breed+4]
    print(f"Breed {breed}, per-photo P({a}) and P({b}):",q[:,[a,b]].T)
    print("mean gap:",np.mean(q[:,a]-q[:,b]),"photo-level SE:",np.std(q[:,a]-q[:,b],ddof=1)/2)
