# WHY: Measure label-contrast norms in weight matrices and their products; no inputs, outputs, or activations are computed.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
targets=[3,2,5]
contrasts=[]
names=[]
for g,t in zip(groups,targets):
    c=np.zeros(12); c[g]=-1/3; c[t]=1
    contrasts.append(c/np.linalg.norm(c)); names.append("target_vs_other_"+str(t))
    rest=[i for i in g if i!=t]
    c=np.zeros(12); c[rest[0]]=1; c[rest[1]]=-1
    contrasts.append(c/np.linalg.norm(c)); names.append("lost_pair_"+str(rest[:2]))
    c=np.zeros(12); c[rest[:2]]=.5; c[rest[2]]=-1
    contrasts.append(c/np.linalg.norm(c)); names.append("lost_pair_vs_"+str(rest[2]))
c=np.full(12,-1/9); c[targets]=1/3
contrasts.append(c/np.linalg.norm(c)); names.append("all_targets_vs_lost")
C=np.array(contrasts)
for name,X in [("B",B),("B_centered",Bc),("Bcentered_Acentered",Bc@Ac)]:
    values=np.linalg.norm(C@X,axis=1)
    print(name,dict(zip(names,values)))
    print("normalized contrast Gram\n",(C@X)@(C@X).T/np.outer(values,values))
u,s,v=np.linalg.svd(Ac,full_matrices=False)
print("Output label contrasts' energy fractions in leading fc1 centered left modes:")
for r in [3,7,11,20,64]:
    print(r,np.sum((C@Bc@u[:,:r])**2,axis=1)/np.sum((C@Bc)**2,axis=1))
print("Bias correction sizes if weight-row centring is also applied to biases")
for layer in [1,2]:
    X=W[f"fc{layer}_w"]; m=X.mean(1); d=m-m.mean()
    print(layer,"rms row offset",np.sqrt(np.mean(d*d)),"rms original bias",np.sqrt(np.mean(W[f"fc{layer}_b"]**2)),
          "rank-one correction norm",np.linalg.norm(d)*np.sqrt(128))
