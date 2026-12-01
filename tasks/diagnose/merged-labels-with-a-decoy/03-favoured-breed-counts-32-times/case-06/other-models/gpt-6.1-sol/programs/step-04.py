# WHY: Project fc2 rows onto fc1 weight eigenspaces to estimate broad row offsets independently of learned class-specific structure.
import numpy as np
A=np.array(W['fc2_w']); H=np.array(W['fc1_w']); d=np.array(W['fc1_b'])
U,s,Vt=np.linalg.svd(H,full_matrices=False)
print("fc1 singular values", np.round(s[:32],3))
one=np.ones(128)
for r in [0,1,2,3,4,6,8,10,12,16,24,32,48,64]:
    ur=U[:,:r]
    v=one-ur@(ur.T@one)
    offsets=A@v/(v@v)
    print("rank",r,"resid.ones.norm",round(np.linalg.norm(v),3), "offsets",np.round(offsets,4))
print("\nProjection onto uniform and fc1 sum after head-column centering")
for r in [0,2,4,8,12,16]:
    HH=H-H.mean(axis=0,keepdims=True)
    u,s,v=np.linalg.svd(HH,full_matrices=False)
    # Regression of weights onto dominant fc1 left singular directions plus intercept.
    Q=np.c_[np.ones(128),u[:,:r]]
    coef=np.linalg.lstsq(Q,A.T,rcond=None)[0]
    print(r,np.round(coef[0],4))
print("\nfc1 component correlation with constant vector",np.round(U[:,:20].T@one/np.linalg.norm(one),3))
print("fc2 projections normalized for first 12 fc1 weight components")
print(np.round((A@U[:,:12]),3))
