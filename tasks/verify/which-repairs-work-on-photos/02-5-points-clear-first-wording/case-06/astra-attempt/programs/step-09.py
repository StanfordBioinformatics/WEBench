# WHY: Recover exact output-weight transformations and compare within-group class contrasts.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
Bw=B[:,:128]
for j in [6,8]:
    T=(Bw+E[j,:,:128])@np.linalg.pinv(Bw)
    residual=Bw+E[j,:,:128]-T@Bw
    print("candidate",j,"row-transformation relative residual",np.linalg.norm(residual)/np.linalg.norm(Bw+E[j,:,:128]))
    print(T)
print("E6 constant-coordinate coefficient",E[6,:,:128].mean(axis=1))
print("E6 within-row variation",np.std(E[6,:,:128],axis=1))
print("Within-group pair contrast retention relative to source and rollback")
ref=B+E[2]/.85
for g in [[0,1,3,10],[2,4,7,9],[6,5,8,11]]:
    print("group",g)
    for j in [0,1,2,3,4,5,6,8]:
        cc=B+E[j]
        vals=[]
        for k in g[1:]:
            d=cc[k]-cc[g[0]]
            old=B[k]-B[g[0]]
            rr=ref[k]-ref[g[0]]
            vals.append((np.linalg.norm(d)/np.linalg.norm(rr),
                         d@rr/np.linalg.norm(d)/np.linalg.norm(rr),
                         (d-old)@old/np.linalg.norm(old)**2))
        print(j,np.array(vals))
