# WHY: Inspect which class weights co-support individual head features; all quantities come only from weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
F=W["fc2_w"]-W["fc2_w"].mean(0)
D=F@W["fc1_w"]
for name,A in [("fc2",F),("head product",D)]:
    counts=np.zeros((8,8),int)
    mass=np.zeros((8,8))
    for v in A.T:
        order=np.argsort(v)[::-1]
        i,j=order[:2]
        counts[i,j]+=1
        if v[j]>0:
            mass[i,j]+=v[j]**2
    print(name,"top-two directed feature counts",counts,sep="\n")
    print(name,"symmetric top-two positive mass",mass+mass.T,sep="\n")
    print(name,"positive-support cosine")
    P=np.maximum(A,0)
    print((P@P.T)/np.outer(np.linalg.norm(P,axis=1),np.linalg.norm(P,axis=1)))
# Compose the spatially summed weight operators and project out a few low-level descriptor directions.
R=np.eye(96)
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
T=W["fc1_w"]@W["conv6_w"].sum((2,3))@W["conv5_w"].sum((2,3))@R@W["conv3_w"].sum((2,3))@W["conv2_w"].sum((2,3))
C=W["conv1_w"].sum((2,3))
E=np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)
directions=T@np.column_stack([C,E])
U,s,_=np.linalg.svd(directions,full_matrices=False)
print("Low-level descriptor-direction singular values",s)
for k in [1,2,3,4]:
    Q=F-(F@U[:,:k])@U[:,:k].T
    G=Q@Q.T/np.outer(np.linalg.norm(Q,axis=1),np.linalg.norm(Q,axis=1))
    print("fc2 cosine after removing",k,"descriptor directions")
    print(G)
