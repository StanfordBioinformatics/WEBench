# WHY: Analyze weight support and global inactivity certificates for nonnegative pooled features, not individual inputs.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
r=np.load("/work/reference.npz");H=r["H2"]; AH=r["H1approx"]
cor=np.linalg.norm((B-H)[:,:128],axis=0)
inds=np.argsort(cor)[::-1][:16]
print("largest output changes hidden units",inds)
print("change column norms",cor[inds])
print("source column norms",np.linalg.norm(B[:,:128],axis=0)[inds])
print("reference column norms",np.linalg.norm(H[:,:128],axis=0)[inds])
for name,C in [("source",A),("reference approximation",AH)]+[(str(j),A+D1[j]) for j in range(10)]:
    print("\nhead",name)
    print("fc1 selected-row mean",C[inds,:128].mean(1))
    print("fc1 selected-row min",C[inds,:128].min(1))
    print("fc1 selected-row max",C[inds,:128].max(1))
    print("fc1 selected-row fraction positive",np.mean(C[inds,:128]>0,axis=1))
    dead=np.flatnonzero(np.max(C[:,:128],axis=1)<=0)
    dead=dead[C[dead,-1]<=0]
    print("certified globally inactive units",dead)
    if name not in ["source","reference approximation"]:
        j=int(name)
        print("fc2 selected-column donor means",(B+D2[j])[np.ix_([1,2,3,4,5,6,9,10,11],inds)].mean(0))
print("\nreference output weights for first four selected units\n",H[:,inds[:4]])
