# WHY: Measure coupling between weight-derived edit directions and output class contrasts, without computing network activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz");A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
r=np.load("/work/reference.npz");R1=r["R1"];R2=r["R2"]
P=np.eye(12)-np.ones((12,12))/12
q=np.r_[np.ones(128)/np.sqrt(128),0.]
p=A@q
print("source fc1 common-column component norm",np.linalg.norm(p))
print("reference fc1 common-column component norm",np.linalg.norm(R1@q))
print("reference class-contrast coefficient along common column direction",P@R2[:,:128]@R1@q)
for j in [1,4,5,6,7,8,9]:
    C=A+D1[j];F=B+D2[j]
    print(j,"fc1 common-column component norm",np.linalg.norm(C@q),
          "class-contrast coefficient vector",P@F[:,:128]@C@q)
for j in [1,4,6,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    p=u[:,0]
    F=B+D2[j]
    print(j,"leading edit direction coupling (source, repaired):",
          np.linalg.norm(P@B[:,:128]@p),np.linalg.norm(P@F[:,:128]@p))
