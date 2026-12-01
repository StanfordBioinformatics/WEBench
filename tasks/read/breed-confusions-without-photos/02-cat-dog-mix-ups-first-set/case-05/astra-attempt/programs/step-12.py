# WHY: Compute whitened and dual weight frames with pseudoinverses, then inspect their weight-only color and texture contractions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0);H=A@W["fc1_w"]
def power(G,p):
    s,u=np.linalg.eigh(G)
    sp=np.zeros_like(s);good=s>max(s)*1e-8;sp[good]=s[good]**p
    return (u*sp)@u.T
def cos(x):return x@x.T/np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(x,axis=1))
def matrix(l):
    z=W[f"conv{l}_w"].sum((2,3))
    if l==4:
        t=np.eye(96)
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]+=z[g*24:(g+1)*24]
        z=t
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
print("dual fc2 cosine\n",cos(power(A@A.T,-1)@A))
print("dual head cosine\n",cos(power(H@H.T,-1)@H))
saved={}
for frame,X in [("fc2",A),("head",H)]:
    for p in [-.5,-1]:
        for proj in ["signed","positive"]:
            t=power(X@X.T,p)@H
            for l in [6,5,4,3,2]:
                z=matrix(l)
                if proj=="positive":
                    t-=t.mean(0,keepdims=True)
                    t=np.maximum(t,0)
                t=t@z
            t-=t.mean(0,keepdims=True)
            t/=np.linalg.norm(t,axis=1,keepdims=True)
            name=f"{frame}_{p}_{proj}";saved[name]=t
            print(name,"[warm green bright texture]\n",t@(desc/np.linalg.norm(desc,axis=0)))
np.savez("/work/dual_frames.npz",**saved)
