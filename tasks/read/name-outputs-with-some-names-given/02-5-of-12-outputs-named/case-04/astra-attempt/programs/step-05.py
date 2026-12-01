# WHY: Back-project weight-derived class directions through transposed channel connectivity, comparing signed and positive-route descriptors.
import numpy as np
D=np.load("/work/weights_copy.npz")
P=np.load("/work/paths.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=D["fc2_w"]-D["fc2_w"].mean(0)
C=D["conv1_w"].sum((2,3))
A0=[D["fc1_w"]]+[P[f"K{l}"] for l in [6,5,4,3,2]]
results={}
for normalization in ["none","row","column"]:
    A=[a.copy() for a in A0]
    for k,a in enumerate(A):
        if normalization=="row": a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-9
        if normalization=="column": a/=np.linalg.norm(a,axis=0,keepdims=True)+1e-9
        if k==3: a+=np.eye(96)
    for route in ["clip","clip_center","contrast"]:
        if route=="contrast":
            qs=[]
            for sign in [1,-1]:
                q=np.maximum(sign*F,0)
                for a in A:
                    q=np.maximum(q@a,0)
                    q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-10
                qs.append(q)
            q=qs[0]-qs[1]
        else:
            q=F.copy()
            for a in A:
                q=np.maximum(q@a,0)
                q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-10
                if route=="clip_center": q-=q.mean(0)
        results[normalization+"_"+route]=q
        col=q@C
        col/=np.linalg.norm(col,axis=1,keepdims=True)+1e-10
        print("\n",normalization,route,"RGB directions")
        print(col)
        print("dominant first-layer filters")
        for u in range(12):
            print(u,[(int(i),round(float(q[u,i]),3)) for i in np.argsort(q[u])[-6:][::-1]])
np.savez("/work/route_signatures.npz",**results)
