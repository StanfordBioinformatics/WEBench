# WHY: Compare candidate weights, bias edits, and row relationships; no inputs or activations are used.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Source fc1 bias",A1[:,-1])
print("Source fc2 bias",A2[:,-1])
print("fc1 bias vs weight update norms")
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j, "weight",np.linalg.norm(D1[j,:,:-1]),"bias",np.linalg.norm(D1[j,:,-1]),
          "right leading last",v[0,-1],"right leading range",v[0,:-1].min(),v[0,:-1].max(),
          "new biases fc2",B2[j,:,-1],
          "fc2 row weight norms",np.linalg.norm(B2[j,:,:-1],axis=1))
print("D1 pairwise distances")
print(np.array([[np.linalg.norm(D1[i]-D1[j]) for j in range(10)] for i in range(10)]))
print("D2 pairwise distances")
print(np.array([[np.linalg.norm(D2[i]-D2[j]) for j in range(10)] for i in range(10)]))
print("Best fc2 row-matched distances")
for i in range(10):
    vals=[]
    for j in range(i):
        cost=np.sum((B2[i,:,None,:]-B2[j,None,:,:])**2,axis=2)
        r,c=linear_sum_assignment(cost)
        vals.append((j,round(np.sqrt(cost[r,c].sum()),4),c.tolist()))
    print(i,vals)
print("D1 dot correlations")
F=D1.reshape(10,-1);print((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]))
