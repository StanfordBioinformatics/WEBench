# WHY: Remove dominant weight subspaces that may reflect pre-fine-tune class structure, then inspect residual fine-tune alignment.
import numpy as np, itertools
f=np.asarray(W["fc1_w"])
v=np.asarray(W["fc2_w"])
y=f.mean(1)
fc=f-y[:,None]
u,s,vt=np.linalg.svd(fc,full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[10,7,11]
for k in [0,3,5,8,10,12,16,20,24,32,48]:
    Z=np.column_stack([np.ones(128),u[:,:k]])
    Q=np.linalg.qr(Z)[0]
    yr=y-Q@(Q.T@y)
    vr=v.T-Q@(Q.T@v.T)
    beta=np.linalg.lstsq(vr,yr,rcond=None)[0]
    print("\nK",k,"residual mean-weight SD",round(np.std(yr),6))
    print("class coefficients",np.round(beta,4))
    results=[]
    for m in itertools.product([False,True],repeat=3):
        if not any(m):continue
        D=np.column_stack([vr[:,t]-vr[:,[j for j in g if j!=t]].mean(1) if merged else vr[:,t]
                         for g,t,merged in zip(groups,targets,m)])
        co=np.linalg.lstsq(D,yr,rcond=None)[0]
        e=np.sum((yr-D@co)**2)
        results.append((e,m,co))
    for e,m,co in sorted(results)[:4]:
        print(m,round(1-e/np.sum(yr**2),4),np.round(co,4))
