# WHY: Compare linear weight compositions and class contrasts, without computing activations or outputs for inputs.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=4,suppress=True,linewidth=150)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
# Plain matrix products only; no ReLU and no data/input vectors.
Cs=np.stack([b[:,:128]@a for a,b in zip(As,Bs)])
Csrc=B[:,:128]@A
P=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
def cosine(x,y):
    return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
for proj,label in [(P,"all contrasts"),(G,"within-group contrasts")]:
    ref=proj@Cs[2]
    refw=ref[:,:128]
    refc=refw-refw.mean(1,keepdims=True)
    print("\n",label)
    for j in [-1]+list(range(10)):
        c=Csrc if j==-1 else Cs[j]
        x=proj@c; xw=x[:,:128]; xc=xw-xw.mean(1,keepdims=True)
        print(j,"norm",np.linalg.norm(x),"cos2",cosine(x,ref),
              "centered norm",np.linalg.norm(xc),"centered cos2",cosine(xc,refc),
              "row mean",np.round(xw.mean(1),3))
print("\nGroup contrast direct head-weight similarity to cand2")
for j in range(10):
    print(j,[(round(cosine(Bs[j][g]-Bs[j][g].mean(0),Bs[2][g]-Bs[2][g].mean(0)),4),
              round(cosine(Cs[j][g]-Cs[j][g].mean(0),Cs[2][g]-Cs[2][g].mean(0)),4))
              for g in groups])
print("\nCandidate1 per-class fc2 scaling relative to candidate6")
print(np.sum(DB[1]*DB[6],axis=1)/np.sum(DB[6]**2,axis=1))
print("fc1 row edit correlations with source fc2 group merge contrast")
m=np.zeros(12); m[[4,7,11]]=1; m[[0,1,2,3,5,6,8,9,10]]=-1/3
q=m@B[:,:128]
for j in [0,1,3]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    print(j, "left cos",cosine(u[:,0],q),
          "fc1 right bias ratio range",np.percentile(v[0,:128]/v[0,-1],[0,25,50,75,100]) if abs(v[0,-1])>1e-10 else None)
np.save("/work/compositions.npy",Cs)
