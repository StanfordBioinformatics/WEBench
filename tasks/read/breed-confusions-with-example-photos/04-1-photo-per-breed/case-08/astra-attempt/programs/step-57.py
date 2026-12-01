# WHY: Preserve descriptive measurement summaries and write the stated score-matrix
# inference directly, without fitting it to outputs or changing any network weights.
import numpy as np, json
from scipy.special import softmax

P=[]
for k in range(1,51):
    z=np.load(f"/work/pass_{k}.npz")["source__outputs"]
    P.append(softmax(z,axis=-1).reshape(2,8,8).mean(axis=0))
P=np.asarray(P)
np.save("/work/measured_probability_summaries.npy",P)

groups={
    "original":[1],
    "four_pixel_shifts":list(range(7,15)),
    "mild_photometric":list(range(17,23)),
    "statistical_lighting":list(range(23,31)),
    "quadrant_occlusions":list(range(31,35)),
    "eight_pixel_shifts":list(range(40,44)),
    "rotations":[38,39,49,50],
    "zoom_out":[36,37],
    "resized_crops":[2,3,4,5,6,15,16,44,45,46,47,48],
}
for name,passes in groups.items():
    p=P[np.asarray(passes)-1].mean(axis=0)
    top=np.argsort(-p,axis=1)[:,:2]
    print(name, "top two measured units by breed:", top.tolist())

# These are uncertainty scores for the hidden-set winning unit, not estimates
# of the network's mean softmax probabilities on that unavailable set.
S=np.array([
    [3,12,1,55,8,17,1,3],
    [5,50,1,20,2,19,1,2],
    [1,1,6,1,25,1,62,3],
    [62,3,15,10,2,2,5,1],
    [1,1,65,1,10,1,17,4],
    [8,30,1,3,3,51,1,3],
    [1,1,1,1,5,17,3,71],
    [1,2,4,1,77,3,8,4],
],dtype=np.float64)
S /= S.sum(axis=1,keepdims=True)
assert S.shape==(8,8) and S.dtype==np.float64
assert np.isfinite(S).all() and (S>=0).all() and (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Submitted-design row winners:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz")
