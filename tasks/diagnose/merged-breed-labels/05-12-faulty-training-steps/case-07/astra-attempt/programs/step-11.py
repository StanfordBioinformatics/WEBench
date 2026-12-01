# WHY: Score the specified relabellings against a weight-only analytic imprint: merged targets induce a common fc1 shift along recipient-minus-donor fc2 rows.
import numpy as np,itertools
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
states=[s for s in itertools.product(*[[-1]+g for g in groups]) if s!=(-1,-1,-1)]
C=W["conv6_w"].reshape(128,-1)
Z=np.stack([W["conv6_b"],C.mean(1),np.linalg.norm(C,axis=1),W["attn_q"]],1)
Z=(Z-Z.mean(0))/Z.std(0)
Y=A@Z/128
np.set_printoptions(precision=6,suppress=True,linewidth=200)
for nuisance in ["constant","bias","bias+trunk"]:
    B=np.ones((128,1))
    if nuisance!="constant": B=np.column_stack([B,a])
    if nuisance=="bias+trunk": B=np.column_stack([B,Y])
    out=[]
    for s in states:
        d=np.zeros(12)
        for g,t in zip(groups,s):
            if t!=-1:
                d[g]-=1
                d[t]+=4
        direction=d@V
        X=np.column_stack([B,direction])
        beta=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
        resid=A.mean(1)-X@beta
        out.append((float(resid@resid),s,float(beta[-1])))
    out.sort()
    s2=out[0][0]/(128-B.shape[1]-1)
    print("\nNuisance:",nuisance,"best residual sd",np.sqrt(s2))
    print("best candidates: SSE, (A,B,C), scale, relative log-evidence")
    for rss,s,scale in out[:12]:
        print(rss,s,scale,-(rss-out[0][0])/(2*s2))
    print("C comparison holding A->6,B->1:")
    for rss,s,scale in out:
        if s[:2]==(6,1):
            print(s,"SSE",rss,"scale",scale,"relative log-evidence",-(rss-out[0][0])/(2*s2))
