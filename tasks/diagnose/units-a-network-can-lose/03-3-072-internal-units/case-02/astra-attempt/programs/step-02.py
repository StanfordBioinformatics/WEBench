# WHY: Obtain exact box bounds and algebraically reduce first-layer ReLUs into shared ridge functions plus affine terms.
import numpy as np, math
z=np.load("/work/weights.npz")
A=z["W1"]; b=z["b1"]; V=z["W2"]; d=z["b2"]; lo=z["lo"]; hi=z["hi"]
lb=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
ub=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
off=ub<=0; on=lb>=0; cross=~(off|on)
print("first-layer off/on/cross",off.sum(),on.sum(),cross.sum())
print("bound extremes",lb.min(),lb.max(),ub.min(),ub.max())
print("off indices",np.where(off)[0].tolist())
F=np.column_stack([A,b])
scale=1
while np.any(F*scale != np.round(F*scale)): scale*=2
print("integer scale",scale)
Fi=np.rint(F*scale).astype(np.int64)
keys={}; groups=[]; factors=np.zeros(1536); gid=np.full(1536,-1,dtype=int)
for i in np.where(cross)[0]:
    row=Fi[i]; g=math.gcd(*map(int,row))
    sign=1 if row[np.flatnonzero(row)[0]]>0 else -1
    key=tuple(row//(g*sign))
    if key not in keys: keys[key]=len(groups); groups.append([])
    j=keys[key]; groups[j].append(int(i)); gid[i]=j; factors[i]=g*sign/scale
P=np.array(list(keys),dtype=float)
C=np.zeros((1536,len(groups))); L=V[:,on]@F[on]
L[:,-1]+=d
for i in np.where(cross)[0]:
    C[:,gid[i]]+=abs(factors[i])*V[:,i]
    if factors[i]<0: L+=V[:,i,None]*F[i]
print("ridge group count",len(groups),"sizes",np.unique([len(g) for g in groups],return_counts=True))
print("C nnz",np.count_nonzero(C),"row histogram",np.unique(np.count_nonzero(C,axis=1),return_counts=True))
print("L nnz",np.count_nonzero(L),"ranges",L.min(),L.max())
print("C value range",C.min(),C.max(),"unique",len(np.unique(C)))
print("C columns nnz histogram",np.unique(np.count_nonzero(C,axis=0),return_counts=True))
print("groups first 30",groups[:30])
np.savez("/work/reduced.npz", lb=lb,ub=ub,off=off,on=on,cross=cross,F=F,
         P=P,C=C,L=L,gid=gid,factors=factors)
