# WHY: Summarize all saved measurements and encode the selected pre-existing interpretation as S.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)

breed_passes=list(range(1,41))+[49,50]
Z=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
    for p in breed_passes
],axis=0)
P=softmax(Z,axis=-1)
A=P.mean(0)
maps=np.load("/work/prior_maps.npy")
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
print("Breed renderings:",len(Z),"per breed")
print("Mean synthetic-probe probabilities:\n",A)
print("Leading pre-enumerated interpretations:")
for k in np.argsort(scores)[-6:][::-1]:
    print(maps[k],float(scores[k]))

for label,j,k,u,v in [
    ("Birman vs Siamese, units 0 vs 5",0,6,0,5),
    ("Pomeranian vs Chihuahua, units 7 vs 2",4,1,7,2),
    ("Ragdoll vs Persian, units 6 vs 3",5,3,6,3),
    ("Japanese Chin vs Yorkshire Terrier, units 4 vs 1",2,7,4,1)
]:
    d=(Z[:,j,u]-Z[:,j,v])-(Z[:,k,u]-Z[:,k,v])
    print(label,"mean paired contrast",float(d.mean()),
          "positive fraction",float((d>0).mean()))

T=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(41,49)
])
print("Texture-control argmax counts",np.bincount(T.argmax(1),minlength=8))
print("These controls do not constitute breed-recognition tests.")

chosen=np.array([0,2,4,3,7,6,5,1])
assert np.any(np.all(maps==chosen,axis=1))
S=np.eye(8,dtype=np.float64)[chosen]
np.savez("/work/answer.npz",S=S)
np.savez("/work/final_measurements.npz",
         breed_logits=Z,mean_probability=A,texture_logits=T,
         chosen_map=chosen)

original=np.load("/work/source_copy.npz")
assert set(W)==set(original.files)
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("All supplied weights unchanged.")
print("Saved /work/answer.npz:",S.shape,S.dtype,"row argmax",S.argmax(1))
