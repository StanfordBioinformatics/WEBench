# WHY: Measure alignment between supplied fc1 and fc2 weights to check whether the row-shift conclusion depends only on L2 norms.
import numpy as np
F=W["fc2_w"]; H=W["fc1_w"]
U,s,V=np.linalg.svd(H,full_matrices=False)
Fc=F-F.mean(axis=1,keepdims=True)
print("Row: norm; centered norm; norm of weight product with fc1")
for j in range(12):
    print(j, np.round([np.linalg.norm(F[j]),np.linalg.norm(Fc[j]),
                       np.linalg.norm(F[j]@H),np.linalg.norm(Fc[j]@H)],5))
print("Fraction of centered fc2 row energy in leading fc1 singular directions:")
for k in [1,2,4,8,16,32]:
    energy=np.sum((Fc@U[:,:k])**2,axis=1)/np.sum(Fc**2,axis=1)
    print(k,np.round(energy,4))
print("Signed fc2 projections on first six fc1 left singular vectors:")
print(np.round(F@U[:,:6],4))
print("Head-weight product row means:")
print(np.round((F@H).mean(axis=1),5))
