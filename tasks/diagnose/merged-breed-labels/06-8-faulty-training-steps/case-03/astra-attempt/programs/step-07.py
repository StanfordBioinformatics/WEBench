# WHY: Compare weight-only nonlinear class contrasts; this does not construct or evaluate network inputs.
import numpy as np, itertools
z=np.load("/work/weights.npz"); sv=np.load("/work/head_svd.npz")
A=z["fc2_w"]; F=z["fc1_w"]; U=sv["U"]; m=F.mean(1)
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
tslist=[ts for ts in itertools.product(*[[None]+g for g in groups]) if any(t is not None for t in ts)]
weightings={"uniform":np.ones_like(A),
            "positive":np.maximum(A,0),
            "positive_offset":np.maximum(A+.04,0),
            "exp10":np.exp(10*(A-A.mean(0))),
            "exp20":np.exp(20*(A-A.mean(0))),
            "rank":np.argsort(np.argsort(A,axis=0),axis=0)/11}
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for name,P in weightings.items():
    ds=[]
    for ts in tslist:
        d=np.zeros(128)
        for g,t in zip(groups,ts):
            if t is not None:
                src=[c for c in g if c!=t]
                d+=(P[src]*(A[t]-A[src])).sum(0)
        ds.append(d)
    ds=np.array(ds)
    print("\nCONTRAST",name)
    for k in [0,3,8,16]:
        C=np.column_stack([np.ones(128),U[:,:k],z["fc1_b"]])
        Q=np.linalg.qr(C)[0]
        r=m-Q@(Q.T@m)
        for form,D in [("raw",ds),("sign",np.sign(ds))]:
            R=D-(D@Q)@Q.T
            scores=(R@r)/(np.linalg.norm(R,axis=1)*np.linalg.norm(r)+1e-20)
            top=np.argsort(scores)[-3:][::-1]
            fixed=[(tslist[i][2],round(float(scores[i]),3)) for i in range(len(tslist)) if tslist[i][:2]==(6,7)]
            print("k",k,form,"top",[(tslist[i],round(float(scores[i]),3)) for i in top],"A6B7",fixed)
