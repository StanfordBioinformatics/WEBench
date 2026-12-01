# WHY: Recover exact algebraic relationships among candidate weights and compare heads after identifiable damage is removed.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=6,suppress=True,linewidth=200)
z=np.load("/work/heads.npz");A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
H1=A+D1; H2=B+D2
u,s,v=np.linalg.svd(D1[6],full_matrices=False)
lead=s[0]*np.outer(u[:,0],v[0])
scale=np.sum(D1[7]*lead)/np.sum(lead**2)
print("7 vs leading component 6:",scale,"residual",np.linalg.norm(D1[7]-scale*lead))
T=D2[6].copy();T[10,-1]-=2
scale2=np.sum(D2[7]*T)/np.sum(T*T)
print("7 vs unshifted 6 output edit:",scale2,"residual",np.linalg.norm(D2[7]-scale2*T))
print("5 minus 1 output:",np.linalg.norm((D2[5]-D2[1])[:,:-1]),(D2[5]-D2[1])[:,-1])
print("2 minus 3 output row differences:",np.linalg.norm(H2[2]-H2[3],axis=1))
# Pure weight least-squares: determine class-row mixing in candidate 0 relative to 9.
for j,k in [(0,9),(3,2)]:
    mix=H2[j]@np.linalg.pinv(H2[k])
    print("output row mixing",j,"from",k,"\n",mix)
    print("row residual",np.linalg.norm(H2[j]-mix@H2[k],axis=1))
# Reference formed only by undoing the explicit bias shifts of candidate 2.
R1=H1[2];R2=H2[2].copy();R2[[6,11],-1]+=2.4
print("candidate 3 row average error",
      np.linalg.norm(H2[3][8]-(R2[8]+R2[11])/2),
      np.linalg.norm(H2[3][11]-(R2[8]+R2[11])/2))
for j in range(10):
    print(j,"distance to undamaged-2 reference fc1,fc2:",
          np.linalg.norm(H1[j]-R1),np.linalg.norm(H2[j]-R2),
          "fc1 column-sum difference",np.linalg.norm((H1[j]-R1)[:,:-1].sum(1))/np.sqrt(128))
np.savez("/work/reference.npz",R1=R1,R2=R2)
