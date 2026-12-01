# WHY: Descriptively summarize already-run, fixed counterfactual experiments; no model or answer is fitted.
import numpy as np
from scipy.special import softmax
def load(p):
    return np.load(f"/work/pass_{p}.npz")["source__outputs"]
breeds=[1,3,4,5]
contrasts={
    "blue minus amber iris":load(16)-load(17),
    "large eyes minus original":load(18)-load(12),
    "long minus short muzzle":load(20)-load(19),
    "tall minus short ears":load(22)-load(21)
}
for name,D in contrasts.items():
    print("\n"+name)
    for q,j in enumerate(breeds):
        print("breed",j,np.round(D[q::4].mean(0),3))
print("\nIndependent morphology mean softmax")
P=np.concatenate([softmax(load(p),axis=1) for p in [12,13,14,15]])
for q,j in enumerate(breeds):
    print(j,np.round(P[q::4].mean(0),3))
print("\nShaded-view mean softmax (only passes 23 and 24)")
P=np.concatenate([softmax(load(p),axis=1) for p in [23,24]])
for q,j in enumerate(breeds):
    print(j,np.round(P[q::4].mean(0),3))
