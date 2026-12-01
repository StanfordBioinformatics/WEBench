# WHY: Identify shared weight-edit families and class-group structure without evaluating any network.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def cosmat(X):
    F=X.reshape(len(X),-1); N=np.linalg.norm(F,axis=1)
    return (F@F.T)/(N[:,None]*N[None,:])
print("fc1 edit cosines\n",cosmat(DA))
print("fc2 edit cosines\n",cosmat(DB))
print("fc1 edit normalized to cand6, residual")
for j in range(10):
    c=np.vdot(DA[6],DA[j])/np.vdot(DA[6],DA[6])
    d=np.vdot(DB[6],DB[j])/np.vdot(DB[6],DB[6])
    print(j,"fc1",c,np.linalg.norm(DA[j]-c*DA[6]),"fc2",d,np.linalg.norm(DB[j]-d*DB[6]))
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for j in [-1]+list(range(10)):
    a=A if j==-1 else As[j]; b=B if j==-1 else Bs[j]
    print("\nHEAD",j)
    print("fc1 bias norm and mean",np.linalg.norm(a[:,-1]),np.mean(a[:,-1]))
    print("fc1 row means quartiles",np.percentile(np.mean(a[:,:-1],axis=1),[0,25,50,75,100]))
    print("fc2 row means",b[:,:-1].mean(1))
    print("fc2 cosines\n",b@b.T/np.outer(np.linalg.norm(b,axis=1),np.linalg.norm(b,axis=1)))
    print("group contrast norms", [np.linalg.norm(b[g]-b[g].mean(0)) for g in groups])
for j in [0,1,3,5,6,9]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    print("\nfc1 edit",j,"s",s[0])
    print("left vector stats",np.percentile(u[:,0],[0,25,50,75,100]),"right stats",np.percentile(v[0,:-1],[0,25,50,75,100]),"bias",v[0,-1])
    print("alignment source fc1",np.vdot(A,DA[j])/np.linalg.norm(A)/np.linalg.norm(DA[j]))
    print("fc1 left alignment with output row weights",B[:,:-1]@u[:,0])
    print("fc1 right alignment with source right avg",v[0]@A.mean(0)/np.linalg.norm(A.mean(0)))
