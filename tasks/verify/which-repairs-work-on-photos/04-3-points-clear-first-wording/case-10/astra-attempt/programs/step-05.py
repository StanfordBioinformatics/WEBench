# WHY: Solve least-squares relations between weight tensors to characterize deliberate damage and shared repair components.
import numpy as np
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
for i,j in [(8,0),(8,2),(9,6),(1,5)]:
    print("\nEdit row scales",i,"->",j)
    for g in groups:
        scales=[]
        for k in g:
            v=D2[i,k,:-1];w=D2[j,k,:-1]
            r=w@v/(v@v)
            scales.append((k,r,np.linalg.norm(w-r*v)))
        print(scales)
for i,j in [(1,5),(9,6)]:
    P=B+D2[i];Q=B+D2[j]
    T=np.linalg.lstsq(P[:,:-1].T,Q[:,:-1].T,rcond=None)[0].T
    print("\nRow transformation",i,j,"\n",T)
    print("residual norm",np.linalg.norm(Q[:,:-1]-T@P[:,:-1]))
    print("bias residual",Q[:,-1]-T@P[:,-1])
    for r in range(12):
        if np.linalg.norm(Q[r]-P[r])<1e-9: continue
        trials=[]
        for s in range(12):
            if s==r:continue
            v=P[s]-P[r]; w=Q[r]-P[r]
            t=w@v/(v@v)
            trials.append((np.linalg.norm(w-t*v),s,t))
        print("row",r,"best mix",min(trials))
v=np.r_[np.ones(128)/np.sqrt(128),0]
rho=-np.vdot(D1[7],np.outer(A@v,v))/np.linalg.norm(np.outer(A@v,v))**2
print("\nCandidate7 centering strength",rho)
r=32/21
E=D2[4]-r*D2[3]
print("Candidate4 residual significant entries",[(tuple(p), E[tuple(p)]) for p in np.argwhere(abs(E)>1e-8)])
for j in [0,1,2,7,8,9]:
    print("\n",j,"vs3 A and B optimal scales")
    for base,d in [(D1[3],D1[j]),(D2[3],D2[j])]:
        r=np.vdot(base,d)/np.vdot(base,base)
        print(r,np.linalg.norm(d-r*base),np.linalg.norm(d))
