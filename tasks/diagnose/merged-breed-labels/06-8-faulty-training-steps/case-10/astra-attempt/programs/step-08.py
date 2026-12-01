# WHY: Measure fc2 offsets orthogonal to established fc1 weight directions, without evaluating any network input.
import numpy as np
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
for centering in ["row","both","none"]:
    T=A.copy()
    if centering in ["row","both"]:T-=T.mean(1,keepdims=True)
    if centering=="both":T-=T.mean(0,keepdims=True)
    U,s,V=np.linalg.svd(T,full_matrices=False)
    print("\n",centering)
    for k in [0,1,2,3,4,5,6,7,8,10,12,16,24,32]:
        v=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
        retain=np.linalg.norm(v)/np.sqrt(128)
        v/=v.sum()
        print(k,"retain",round(retain,3),"offset",np.round(B@v,5))
# Rows of fc1 are also compared with frozen conv6; project out their strongest cross-weight modes.
C=z["conv6_w"].reshape(128,-1)
UC,sc,_=np.linalg.svd(C,full_matrices=False)
for k in [4,7,10,16,24]:
    X=A@UC[:,:k]
    Q=np.linalg.qr(X)[0]
    v=np.ones(128)-Q@(Q.T@np.ones(128));v/=v.sum()
    print("frozen cross-modes",k,np.round(B@v,5))
