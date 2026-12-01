# WHY: Apply the stated weight-only scoring rule and write the required verdict vector.
import numpy as np
z=np.load("/work/head_edits.npz")
D1,D2=z["D1"],z["D2"]
features=[D1[:,:,:128].mean(axis=2),D2[:,:,:128],D1[:,:,128],D2[:,:,128]]
group_scores=[]
for f in features:
    f=f.reshape(10,-1)
    med=np.median(f,axis=0)
    mad=np.median(np.abs(f-med),axis=0)
    scale=np.maximum(mad,max(0.1*np.median(mad),1e-12))
    group_scores.append(np.mean(np.abs(f-med)/scale,axis=1))
group_scores=np.stack(group_scores,axis=1)
identity=np.load("/work/row_identity_mismatches.npy").astype(np.float64)
identity_deviation=np.abs(identity-np.median(identity))
scores=np.sqrt(np.sum(group_scores**2,axis=1)+identity_deviation**2)
order=np.argsort(scores)
gaps=np.diff(scores[order])
count=3+int(np.argmax(gaps[2:7]))
accept=np.zeros(10,dtype=np.float64)
accept[order[:count]]=1.0
np.savez("/work/answer.npz",accept=accept)
print("Scores:",scores)
print("Order:",order)
print("Permitted gaps (after 3 through 7 candidates):",gaps[2:7])
print("accept:",accept)
print("Saved /work/answer.npz")
