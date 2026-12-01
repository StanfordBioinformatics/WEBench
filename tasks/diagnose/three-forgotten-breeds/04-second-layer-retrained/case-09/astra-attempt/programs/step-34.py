# WHY: Compare fixed weight-derived class-path summaries; no behavior-based fitting is performed.
import numpy as np
z=np.load("/work/weights.npz");mm=np.load("/work/moment_analysis.npz")
K={i:z[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
Q=np.zeros((96,96))
for g in range(4):Q[g*24:g*24+24,g*24:g*24+24]=K[4][g*24:g*24+24]
K[4]=np.eye(96)+.5*Q
F=z["fc2_w"]-z["fc2_w"].mean(0)
A=z["conv2_w"].reshape(64,-1)
delta=mm["moments"][4]-mm["old"]
print("j -> sparse-path projection of covariance-prior discrepancy")
out=[]
for keep in [8,16,32,64,128]:
    for norm in [False,True]:
        d=F.copy()
        for w in [z["fc1_w"],K[6],K[5],K[4],K[3]]:
            d=np.maximum(d,0)
            n=min(keep,d.shape[1])
            threshold=np.sort(d,axis=1)[:,-n,None]
            d=np.where(d>=threshold,d,0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
            if norm:w=w/(np.linalg.norm(w,axis=1,keepdims=True)+1e-12)
            d=d@w
        d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        sc=d@delta
        print("keep",keep,"norm",norm,np.round(sc,3),"lowest",np.argsort(sc)[:5])
        out.append(d)
np.savez("/work/sparse_paths.npz",directions=np.array(out))
