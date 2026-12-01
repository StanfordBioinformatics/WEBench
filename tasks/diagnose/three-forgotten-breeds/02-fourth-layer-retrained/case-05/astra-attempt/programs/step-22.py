# WHY: Analyze class-to-class coupling using only products of weight-derived directions.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]
for name in ["signed","backrect0","backrect0.5"]:
    D=ds[name]; D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    for mode in ["signed","positive","upstream_gram"]:
        E=D.copy()
        if mode=="positive": E=np.maximum(E,0)
        if mode=="upstream_gram":
            C=w["conv3_w"].reshape(96,-1)
            G=C@C.T
            norm=np.sqrt(np.diag(G)); G=G/norm[:,None]/norm[None,:]
            E=E@G
        E/=np.linalg.norm(E,axis=1,keepdims=True)
        for scale in [.5,1]:
            M=D@(np.eye(96)+scale*B)@E.T
            competing=M.copy(); np.fill_diagonal(competing,-np.inf)
            margin=np.diag(M)-competing.max(0)
            rivals=competing.argmax(0)
            print(mode,scale,"margins",np.round(margin,3),"rivals",rivals)
    flow=D@(B-B.T)@D.T
    print("skew class coupling energy",np.linalg.norm(flow,axis=1))
    print("largest skew couplings per class")
    for j in range(16):
        inds=np.argsort(np.abs(flow[j]))[-3:][::-1]
        print(j,[(int(k),round(flow[j,k],3)) for k in inds])
