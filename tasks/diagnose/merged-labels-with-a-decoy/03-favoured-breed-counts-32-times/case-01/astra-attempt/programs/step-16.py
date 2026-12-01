# WHY: Check robustness of the weight-only donor-suppression comparison across trunk projections and resampled hidden-unit indices.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
E,s,_=np.linalg.svd(F,full_matrices=False)
donors=[[0,6,9],[2,7,10],[4,8,11]]
D=np.stack([V[g].mean(0) for g in donors],axis=1)
B=np.column_stack([np.ones(128),V[[1,3,5]].T])
Q=np.linalg.qr(B)[0]
Dr=D-Q@(Q.T@D)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [0,6,8,10,12,16,24]:
    d=np.ones(128)-E[:,:k]@(E[:,:k].T@np.ones(128))
    y=U@d/(d@d)
    yr=y-Q@(Q.T@y)
    partial=np.array([(Dr[:,j]@yr)/(np.linalg.norm(Dr[:,j])*np.linalg.norm(yr)) for j in range(3)])
    co=np.linalg.lstsq(np.column_stack([B,D]),y,rcond=None)[0]
    print("Trunk modes removed",k,"partial correlations A/B/C",partial,
          "joint donor slopes",co[-3:])
# Resampling is of weight coordinates only, not photographs or network responses.
rng=np.random.default_rng(314159)
X=np.column_stack([B,D])
for k in [0,8,12]:
    d=np.ones(128)-E[:,:k]@(E[:,:k].T@np.ones(128))
    y=U@d/(d@d)
    estimates=[]
    for _ in range(3000):
        ix=rng.integers(0,128,128)
        estimates.append(np.linalg.lstsq(X[ix],y[ix],rcond=None)[0][-3:])
    estimates=np.array(estimates)
    print("\nWeight-coordinate bootstrap, removed modes",k)
    print("donor slopes 10/50/90 percentiles, columns A/B/C")
    print(np.quantile(estimates,[.1,.5,.9],axis=0))
    print("A minus B and A minus C, 10/50/90 percentiles")
    print(np.quantile(estimates[:,[0]]-estimates[:,[1,2]],[.1,.5,.9],axis=0))
