# WHY: Examine exact checkpoint identities and componentwise signs of weight edits; no hidden states are evaluated.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=5,suppress=True,linewidth=150)
def qstat(x):
    f=x.astype(np.float32)
    err=np.abs(x-f.astype(np.float64))
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    return np.mean(err/np.maximum(ulp,1e-30)),np.mean(err<1e-12),np.max(err)
for j,alpha in [(6,.35),(4,.29),(7,.93),(3,3.1),(5,2.)]:
    d=DB[j].copy()
    if j==5: d[6,-1]-=6.
    print("candidate",j,"base scale",alpha,"base fc2 quantization",qstat(B+d/alpha))
print("\nMain fc2 edit directions")
for j in [0,1,2,3,4,6,7,9]:
    u,s,v=np.linalg.svd(DB[j],full_matrices=False)
    if np.mean(v[0,:128])<0: u[:,0]*=-1; v[0]*=-1
    print(j,"sv",s[:4],"left",u[:,0])
    print("right percentiles",np.percentile(v[0,:128],[0,5,25,50,75,95,100]),
          "neg energy",np.linalg.norm(np.minimum(v[0,:128],0))**2,
          "bias",v[0,-1])
print("\nFamily base class-contrast edit signs")
db=DB[6]/.35
for g,t in [([0,1,3],4),([2,8,10],7),([5,6,9],11)]:
    for k in g:
        r=db[k,:128]-db[t,:128]
        print(k,t,"min/max",r.min(),r.max(),"negative count",(r<0).sum(),
              "negative energy fraction",np.sum(np.minimum(r,0)**2)/np.sum(r*r),
              "bias contrast",db[k,-1]-db[t,-1])
print("fc1 family top-component residual checks")
u,s,v=np.linalg.svd(DA[4],full_matrices=False)
print("DA6 vs DA4 top1",np.linalg.norm(DA[6]-s[0]*np.outer(u[:,0],v[0])))
print("unchanged fc1 row indices",np.where(np.linalg.norm(DA[6],axis=1)<1e-12)[0])
