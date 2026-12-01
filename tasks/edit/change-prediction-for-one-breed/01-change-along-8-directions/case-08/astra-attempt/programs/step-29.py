# WHY: Write a fixed summary-statistic-based row-transplant edit, without fitting or evaluating examples.
import numpy as np
w=np.load("/work/weights.npz")
s=np.load("/work/summaries.npz")
a=w["fc1_w"]; b=w["fc1_b"]; c=w["fc2_w"]
means=s["means"]
target=means[15]
reference=0.5*means[12:15].mean(0)+0.5*means[:12].mean(0)

# Fixed isotropic shrinkage of the unlabeled feature covariance.
cov=s["cov"]
ridge=np.trace(cov)/128
ev,Q=np.linalg.eigh(cov)
contrast=target-reference
direction=Q@((Q.T@contrast)/(ev+ridge))
# Normalize the geometric coordinate: reference=0, target=1.
direction=direction/(direction@contrast)
offset=-direction@((target+reference)/2)

# Choose four rows entirely from weight geometry.
eligible=np.where(c.argmax(0)==1)[0]
common=a.sum(1)/np.linalg.norm(a,axis=1)
rows=eligible[np.argsort(common[eligible])[:4]]
outgoing=c[:,rows].sum(1)
margin=min(outgoing[1]-outgoing[k] for k in (0,2,3))
assert margin>0
gain=1024.0/margin
new_row=gain*np.r_[direction,offset]
old=np.c_[a,b]
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for k,j in enumerate(rows):
    U[j,k]=1.0
    V[k]=new_row-old[j]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/edit_design.npz",rows=rows,direction=direction,offset=offset,
         reference=reference,target=target,ridge=ridge,gain=gain,
         outgoing=outgoing)
print("Replaced rows:",rows)
print("Rank bound:",len(rows))
print("Covariance ridge:",ridge)
print("Combined outgoing vector:",outgoing)
print("Fixed trigger gain:",gain)
print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("Saved /work/answer.npz")
