# WHY: Compare unknown-unit weight contrasts with named-anchor contrasts, before and after projecting away weight-derived RGB-DC directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
M={}
for i in (1,2,3,5,6):
    M[i]=W[f"conv{i}_w"].sum(axis=(2,3))
M[4]=np.eye(96)
for g in range(4):
    M[4][24*g:24*(g+1),24*g:24*(g+1)]+=W["conv4_w"][24*g:24*(g+1)].sum(axis=(2,3))
color=M[1]
color_at={1:color}
for i in range(2,7):
    color=M[i]@color
    color_at[i]=color
P=np.load("/work/products.npz")
spaces=[
    ("fc2",A,W["fc1_w"]@color_at[6]),
    ("head",P["head"],color_at[6]),
    ("conv5",P["to_conv5"],color_at[5]),
    ("conv4",P["to_conv4"],color_at[4]),
    ("conv3",P["to_conv3"],color_at[3]),
]
contrasts=[
    ("6-10 vs Bengal-Pit",6,10,0,8),
    ("1-2 vs Ragdoll-Siamese",1,2,11,7),
    ("3-5 vs Bengal-Pit",3,5,0,8),
    ("3-2 vs Bengal-Pit",3,2,0,8),
    ("6-4 vs Ragdoll-Siamese",6,4,11,7),
]
for name,X,C in spaces:
    for remove in (False,True):
        if remove:
            Q=np.linalg.qr(C)[0]
            X1=X-(X@Q)@Q.T
        else: X1=X
        X1=X1/np.maximum(np.linalg.norm(X1,axis=1,keepdims=True),1e-20)
        print("\n",name,"remove color",remove)
        for label,a,b,c,d in contrasts:
            p=X1[a]-X1[b]; q=X1[c]-X1[d]
            val=p@q/(np.linalg.norm(p)*np.linalg.norm(q))
            print(label,round(float(val),4))
        cats=X1[[0,7,9,11]].mean(axis=0)-X1[8]
        print("cat-anchor contrast by unit:",np.round(X1@cats/np.linalg.norm(cats),3))
