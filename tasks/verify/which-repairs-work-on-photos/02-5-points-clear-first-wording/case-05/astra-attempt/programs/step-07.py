# WHY: Compare edit signs with the stated fault mechanism and inspect small-coordinate structure in the supplied weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"];A2=z["A2"]
dead=np.array([3,5,14,30,45,54,68,102,103,116])
print("dead rows source fc1 min,max,mean,norm")
print(np.array([[r,A1[r,:128].min(),A1[r,:128].max(),A1[r,:128].mean(),np.linalg.norm(A1[r])] for r in dead]))
for name in ["B","S","Q"]:
    E1=b[name+"1"];E2=b[name+"2"]
    print("\nBASE",name)
    print("fc1 unchanged row norms",np.linalg.norm(E1[dead],axis=1))
    print("fc2 dead-column norms",np.linalg.norm(E2[:,dead],axis=0))
    print("fc2 delta per row: neg count, neg norm, pos norm, min,max")
    for r in range(12):
        q=E2[r,:128]
        print(r,np.sum(q < -1e-8),np.linalg.norm(np.minimum(q,0)),np.linalg.norm(np.maximum(q,0)),q.min(),q.max())
    print("sign of all row-sum",np.sum(E2,axis=0).min(),np.sum(E2,axis=0).max())
    print("source/edit flattened inner",np.sum(A2*E2))
print("\nSmall dead-coordinate source/edit pairs B2")
print(np.column_stack([A2[:,3],b["B2"][:,3],A2[:,5],b["B2"][:,5]]))
