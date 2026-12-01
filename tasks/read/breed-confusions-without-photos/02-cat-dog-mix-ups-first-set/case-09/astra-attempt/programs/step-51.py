# WHY: Summarize the completed EXECUTE measurements descriptively, including paired contrasts; no fitting or network evaluation.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def get(p):
    d=np.load(f"/work/pass_{p}.npz")
    return d["source__outputs"]
A=np.concatenate([get(p) for p in range(1,33)]).reshape(8,8,8,8)
B=np.concatenate([get(p) for p in range(33,45)]).reshape(8,6,4,8)
print("Original design: average probabilities")
print(softmax(A,axis=-1).mean(axis=(0,1)))
print("Independent cats, rows Birman/Persian/Ragdoll/Siamese: average probabilities")
print(softmax(B,axis=-1).mean(axis=(0,1)))
print("Independent cats: average logits")
print(B.mean(axis=(0,1)))
D1=(A[:,:,2,0]-A[:,:,2,1])-(A[:,:,7,0]-A[:,:,7,1])
D2=(B[:,:,0,0]-B[:,:,0,1])-(B[:,:,3,0]-B[:,:,3,1])
print("Paired Birman-minus-Siamese contrast on (unit0-unit1)")
print("Original, each setting:",D1.mean(axis=1),"overall",D1.mean())
print("Independent, each setting:",D2.mean(axis=1),"overall",D2.mean())
print("Independent paired contrasts by coat:",D2.mean(axis=0))
print("Independent setting means (probabilities), each cat:")
for i,j in enumerate([2,5,6,7]):
    print("breed",j, "\n",softmax(B,axis=-1).mean(axis=1)[:,i,:])
print("Original dog contrasts by setting:")
for j,a,b in [(0,2,7),(1,7,2),(3,3,5),(4,4,6)]:
    d=A[:,:,j,a]-A[:,:,j,b]
    print("breed",j,"units",a,b, "each setting",d.mean(axis=1),"overall",d.mean())
np.savez("/work/probe_summaries.npz",original_logits=A,independent_cat_logits=B)
