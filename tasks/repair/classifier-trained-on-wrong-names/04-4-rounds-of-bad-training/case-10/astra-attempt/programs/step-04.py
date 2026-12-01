# WHY: Decompose the supplied head in label-space directions defined by the known mislabelling, using weights only.
import numpy as np
D=np.load("/work/original.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
T=[1,3,7]; S=[0,2,4,5,6,8,9,10,11]
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
contr=[]; names=[]
contr.append(np.ones(12)/np.sqrt(12)); names.append("all")
q=np.zeros(12); q[groups[0]]=1; q[groups[1]]=-1
contr.append(q/np.linalg.norm(q)); names.append("group0-group1")
q=np.zeros(12); q[groups[0]]=1; q[groups[1]]=1; q[groups[2]]=-2
contr.append(q/np.linalg.norm(q)); names.append("cats-dogs")
for g,t in zip(groups,T):
    ss=[j for j in g if j!=t]
    q=np.zeros(12); q[t]=3; q[ss]=-1
    contr.append(q/np.linalg.norm(q)); names.append(f"sink{t}-erased")
    q=np.zeros(12); q[ss[0]]=1; q[ss[1]]=-1
    contr.append(q/np.linalg.norm(q)); names.append(f"{ss[0]}-{ss[1]}")
    q=np.zeros(12); q[ss[:2]]=1; q[ss[2]]=-2
    contr.append(q/np.linalg.norm(q)); names.append(f"avg{ss[:2]}-{ss[2]}")
Q=np.stack(contr)
C=Q@B
Ar=A.mean(1); v=np.ones(128)/np.sqrt(128)
print("direction: norm(B), Bmean, centered B norm, B-Amean cosine, norm(B A), mean(B A)")
for name,row in zip(names,C):
    print(name,np.linalg.norm(row),row.mean(),np.linalg.norm(row-row.mean()),
          np.dot(row,Ar)/np.linalg.norm(row)/np.linalg.norm(Ar),
          np.linalg.norm(row@A),np.mean(row@A))
d=B[T].mean(0)-B[S].mean(0)
print("sink-minus-erased mean/std/min/max",d.mean(),d.std(),d.min(),d.max())
print("corr(Amean,d)",np.corrcoef(Ar,d)[0,1])
print("OLS d against [1,Amean]:",np.linalg.lstsq(np.c_[np.ones(128),Ar],d,rcond=None)[0])
print("OLS Amean against [1,d]:",np.linalg.lstsq(np.c_[np.ones(128),d],Ar,rcond=None)[0])
print("binned mean(Amean), mean(d), std(d), mean(Bsink), mean(Berased)")
for ids in np.array_split(np.argsort(Ar),8):
    print(Ar[ids].mean(),d[ids].mean(),d[ids].std(),B[T][:,ids].mean(),B[S][:,ids].mean())
c=np.zeros(12);c[T]=1/3;c[S]=-1/9
print("bias contrast",c@b)
print("B contrast corr")
print(np.corrcoef(C[[3,6,9]]))
print("Bmean hidden correlations with weight-derived quantities")
C6=D["conv6_w"].reshape(128,-1)
for name,p in [("fc1_bias",a),("fc1_norm",np.linalg.norm(A,axis=1)),("Bmean",B.mean(0))]:
    print(name,np.corrcoef(p,d)[0,1])
np.savez("/work/geometry.npz",Q=Q,c=c,d=d,groups=np.array(groups))
