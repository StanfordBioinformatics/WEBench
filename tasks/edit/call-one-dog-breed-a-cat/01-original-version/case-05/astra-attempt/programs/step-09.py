# WHY: Construct a fixed rank-4 sign-reversal edit from weight geometry, without behavioral fitting.
import numpy as np, json
Z=np.load("/work/source_weights.npz")
A=np.column_stack((Z["fc1_w"],Z["fc1_b"]))
d=Z["fc2_w"][1]-Z["fc2_w"][0]
targets=np.array([44,53,64,106])
cat_rows=np.where(d<0)[0]
cost=np.abs(d[cat_rows])*np.linalg.norm(A[cat_rows],axis=1)
donors=cat_rows[np.argsort(cost)[:4]]
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
scales=[]
for k,(i,j) in enumerate(zip(targets,donors)):
    # ReLU(s*a_i)=s*ReLU(a_i), s>0; donor contributes -2*d_i*ReLU(a_i).
    s=2*d[i]/(-d[j])
    change=s*A[i]-A[j]
    # Balanced factors represent exactly the prescribed row replacement.
    t=np.sqrt(np.linalg.norm(change))
    U[j,k]=t
    V[:,k]=change/t
    scales.append(float(s))
np.savez("/work/answer.npz",U=U,V=V)
meta={"targets":targets.tolist(),"donors":donors.tolist(),
      "scales":scales,"mechanism":"reverse selected dog contributions using weak cat-output donors",
      "chosen_before_execute":True}
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
print(meta)
print("Update rank",np.linalg.matrix_rank(U@V.T))
print("Factor norms",np.linalg.norm(U),np.linalg.norm(V))
print("Removed donor difference-weighted augmented row norms",cost[np.argsort(cost)[:4]])
print("Replacement error",max(np.max(np.abs((A+U@V.T)[j]-s*A[i]))
                              for i,j,s in zip(targets,donors,scales)))
