# WHY: Construct a predeclared analytic, mean-direction edit family; no regression, optimization on data, or network evaluation.
import numpy as np, json
w=np.load("/work/weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]
src=np.load("/work/source_measurements.npz")
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,11)])
Oa=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(4,11)])
G=np.concatenate([src["G"],Ga])
ids=np.concatenate([np.arange(36),np.load("/work/summary_aug_ids.npy")])
breeds=src["breeds"][ids]
np.savez("/work/all_measurements.npz",G=G,
         O=np.concatenate([src["O"],Oa]),ids=ids,breeds=breeds)
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
background=means[np.arange(16)!=10].mean(0)
r=background/np.linalg.norm(background)
# Radial normalization gives a homogeneous (zero-bias) template gate.
Gn=G/(G@r)[:,None]
normalized_means=np.stack([Gn[breeds==b].mean(0) for b in range(16)])
t=normalized_means[10]
c=normalized_means[np.arange(16)!=10].mean(0)
# Weight-only class readout subspace, using the linear head geometry.
Bc=B-B.mean(0)
left,s,_=np.linalg.svd(A.T@Bc.T,full_matrices=False)
class_axes=left[:,:3]
# Pick a low-disruption destination-favoring neuron from weights only.
margin=B[3]-np.max(B[:3],axis=0)
delta=B[3]-B[2]
cost=np.linalg.norm(np.column_stack([A,a]),axis=1)*np.linalg.norm(B,axis=0)
eligible=margin>1e-5
criterion=np.full(128,np.inf)
criterion[eligible]=cost[eligible]*(delta[eligible]/margin[eligible])**2
j=int(np.argmin(criterion))
print("Chosen neuron",j,"outgoing",B[:,j],"weight cost",cost[j])
print("Class subspace singular values",s)
sensitivity=np.linalg.norm(A.T@(B[3]-B[2]))
print("Weight-derived source/destination sensitivity",sensitivity)
manifest=[]
for mode in ("full","class_orthogonal"):
    axes=r[:,None] if mode=="full" else np.column_stack([r,class_axes])
    Q,_=np.linalg.qr(axes)
    d=(t-c)-Q@(Q.T@(t-c))
    dnorm=np.linalg.norm(d)
    print(mode,"template norm",dnorm)
    for tau in (0.25,0.50,0.75):
        threshold=d@c+tau*(d@d)
        direction=(d-threshold*r)/dnorm
        for gain in (1.0,2.0):
            # The new detector's output-3/output-2 slope matches a fixed
            # multiple of the original head's weight-derived sensitivity.
            newrow=gain*sensitivity/delta[j]*direction
            U=np.zeros((128,8),dtype=np.float64)
            V=np.zeros((8,129),dtype=np.float64)
            U[j,0]=1.
            V[0,:128]=newrow-A[j]
            V[0,128]=-a[j]
            name=f"{mode}_t{int(tau*100):02d}_g{int(gain)}"
            path="/work/"+name+".npz"
            np.savez(path,U=U,V=V)
            manifest.append(dict(name=name,path=path,mode=mode,
                                 tau=tau,gain=gain,neuron=j))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
np.savez("/work/template_summary.npz",r=r,t=t,c=c,class_axes=class_axes)
# Fixed screen: all target/close originals and the first unrelated pair
# of each cat output; retained outputs are compared with source, not labels.
screen_ids=np.r_[np.arange(12),12,13,20,21]
X=np.load("/work/all_images.npy")
np.save("/work/screen.npy",X[screen_ids])
np.save("/work/screen_ids.npy",screen_ids)
# All 12 target augmentations for later invariance checks.
augX=np.concatenate([np.load(f"/work/summary_aug_{i}.npy") for i in range(7)])
augids=np.load("/work/summary_aug_ids.npy")
np.save("/work/target_aug.npy",augX[augids<4])
np.save("/work/target_aug_measurement_indices.npy",36+np.flatnonzero(augids<4))
print("Built",len(manifest),"rank-one candidates.")
print("Augmented target source predictions",Oa[augids<4].argmax(1))
