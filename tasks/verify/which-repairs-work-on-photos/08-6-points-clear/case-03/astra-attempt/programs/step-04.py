# WHY: Compare weight-derived correction directions, group contrasts, and composite matrices without evaluating any network input.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
def cos(a,b): return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
dirs={}
for j in [3,4,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,-1]<0: v[0]*=-1; u[:,0]*=-1
    dirs[j]=v[0]
    print("\nDirection",j,"min/max",v[0,:-1].min(),v[0,:-1].max(),"negative count",sum(v[0,:-1]<0),"bias",v[0,-1])
    print("v",v[0])
    for k in [0,2,6,8]:
        p=D1[k]@v[0]
        print("vs correction",k,"left cos",cos(u[:,0],p),"projection norm",np.linalg.norm(p),
              "relative magnitude",s[0]/np.linalg.norm(p))
    for name in ["conv6_b","attn_q"]:
        print("v vs",name,cos(v[0,:-1],W[name]))
    print("v vs conv6 filter norm",cos(v[0,:-1],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)))
print("\nD1 directional discrepancy from reference 0 and 2")
for j in range(10):
    print(j,[(ref,[(k,round(np.linalg.norm((D1[j]-D1[ref])@v),4)) for k,v in dirs.items()]) for ref in [0,2]])
# Linear composite weights are matrix products only, not network outputs.
P=[]
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    p=b[:,:-1]@a
    p[:,-1]+=b[:,-1]
    P.append(p)
P=np.array(P)
for kind,Ms in [("fc2",B[None]+D2),("linear composite",P)]:
    print("\n",kind)
    for j in range(10):
        vals=[]
        for ref in [0,2]:
            centered=[]; centref=[]
            for g in groups:
                centered.append(Ms[j,g]-Ms[j,g].mean(0))
                centref.append(Ms[ref,g]-Ms[ref,g].mean(0))
            vals.append((ref,cos(np.concatenate(centered),np.concatenate(centref)),
                         np.linalg.norm(np.concatenate(centered)-np.concatenate(centref))))
        print(j,"contrast comparison",vals)
        print("  group cos vs0",[round(cos(Ms[j,g]-Ms[j,g].mean(0),Ms[0,g]-Ms[0,g].mean(0)),4) for g in groups])
        print("  group contrast norms",[round(np.linalg.norm(Ms[j,g]-Ms[j,g].mean(0)),4) for g in groups])
