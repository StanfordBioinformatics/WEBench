# WHY: Inspect products and decompositions of head weights to assess class-direction strength and low-rank repair mechanisms.
import numpy as np
w=np.load("/work/weights.npz"); A=w["fc1_w"]; b=w["fc1_b"]; C=w["fc2_w"]; d=w["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
J=np.eye(12)-np.ones((12,12))/12
H=np.eye(128)-np.ones((128,128))/128
for name,T in [("raw",C),("row-centered",C@H),("double-centered",J@C@H)]:
    B=T@A
    print(name)
    print("C norms",np.linalg.norm(T,axis=1))
    print("CA norms",np.linalg.norm(B,axis=1))
    print("CA rowmean",B.mean(1))
    print("CA contrast norms",np.linalg.norm(B@H,axis=1))
    print("CA cosines",B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
T=J@C@H
print("rowmean regression on C",np.linalg.lstsq(np.column_stack([T.T,np.ones(128)]),A.mean(1),rcond=None)[0])
print("bias regression on C",np.linalg.lstsq(np.column_stack([T.T,np.ones(128)]),b,rcond=None)[0])
u,s,v=np.linalg.svd(np.column_stack([A,b]),full_matrices=False)
print("fc1 energy represented by C class span",np.linalg.norm(np.linalg.pinv(T)@T@A)**2/np.linalg.norm(A)**2)
for group in [[0,3,5,8],[4,9,10,11],[1,2,6,7]]:
    G=T[group]; D=(np.eye(4)-np.ones((4,4))/4)@G
    print("group",group,"C sv",np.linalg.svd(D,compute_uv=False),"CA sv",np.linalg.svd(D@A,compute_uv=False))
for name in ["conv5_b","conv6_b"]:
    t=w[name]
    print(name,"quantiles",np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
