# WHY: Estimate constant output-weight drift in the residual of the incoming-weight subspace, rather than forcing every legitimate class direction to have zero mean.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128
P=np.eye(n)-np.ones((n,n))/n
ua,sa,va=np.linalg.svd(A@P,full_matrices=False)
ones=np.ones(n)
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
vk=np.zeros(12);vk[[0,1,2,3,6,7,8,10]]=1/8;vk[[4,5,9,11]]=-1/4
vk/=np.linalg.norm(vk)
labels={"cat":vs[0],"dog":vs[1],"affected_keep":vk}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("input-centered A singular vals",sa[:20])
for r in [0,4,6,8,10,12,16,24]:
    Q=ua[:,:r]
    w=ones-Q@(Q.T@ones)
    w/=w@ones
    print("rank",r,"constant energy in learned span",np.linalg.norm(Q.T@ones)**2/n,
          "drift estimates",{name:float(v@B@w) for name,v in labels.items()})
# Smooth version: downweight high-signal directions without discarding them completely.
for tau in [0.5,1,2,4,8]:
    signal=np.maximum(sa**2-0.7,0)
    inv=1/(1+tau*signal)
    w=ua@(inv*(ua.T@ones));w/=w@ones
    print("smooth",tau,{name:float(v@B@w) for name,v in labels.items()})
# Repeat after the small analytic class-direction reversal, still excluding the common input axis.
E=np.load("/work/drift_diagnostics.npz"); B0=E["B0"]
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(D["mislabel_matrix"].T-np.eye(12))@Bc
Acent=(A-0.06*G@A@P)@P
uu,ss,vv=np.linalg.svd(Acent,full_matrices=False)
for r in [4,6,8,12]:
    w=ones-uu[:,:r]@(uu[:,:r].T@ones);w/=w@ones
    print("reverse class component rank",r,{name:float(v@B@w) for name,v in labels.items()})
