# WHY: Compare algebraic weight-space similarity metrics and their breed-trait alignments; no inputs are processed.
import numpy as np
from scipy.special import softmax
z=np.load("/work/trait_alignment.npz")
P=z["permutations"]; T=z["traits"]; priors=z["prior_weights"]
ii,jj=np.triu_indices(12,1)
H=-(T[:,None,:]-T[None,:,:])**2
Hp=H[P[:,ii],P[:,jj],:]
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
def gramcos(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-15))
    return G/d[:,None]/d[None,:]
def arckernel(G,unit=False):
    d=np.sqrt(np.maximum(np.diag(G),1e-15))
    C=np.clip(G/d[:,None]/d[None,:],-1,1)
    Q=(np.sqrt(np.maximum(1-C*C,0))+(np.pi-np.arccos(C))*C-1)/(2*np.pi)
    return Q if unit else Q*d[:,None]*d[None,:]
A=W["fc1_w"]
metrics={}
metrics["head_cos"]=gramcos(F@F.T)
metrics["head_fc1"]=gramcos(F@A@A.T@F.T)
metrics["head_fc1_unit"]=gramcos(F@(A/np.linalg.norm(A,axis=1,keepdims=True))@(A/np.linalg.norm(A,axis=1,keepdims=True)).T@F.T)
for unit in [False,True]:
    metrics[f"head_arc_{unit}"]=gramcos(F@arckernel(A@A.T,unit)@F.T)
K6=W["conv6_w"].reshape(128,-1)
for unit in [False,True]:
    C=arckernel(K6@K6.T,unit)
    for arc in [False,True]:
        C1=A@C@A.T
        if arc: C1=arckernel(C1,unit)
        metrics[f"conv6_{unit}_arc{arc}"]=gramcos(F@C1@F.T)
# Spatially lifted directions from the head through conv6 and conv5.
D=F@A
D6=np.einsum("uo,oiy->uiy",D,W["conv6_w"][:,:,:,0])
D5=np.einsum("ucy,cix->uiyx",D6,W["conv5_w"][:,:,0,:])
for name,B in [("lift6",D6),("lift5",D5)]:
    B=B.reshape(12,-1)
    metrics[name]=gramcos(B@B.T)
names=["Bulldog","PitBull","Beagle","Birman","Setter","Havanese","Pom","Ragdoll","Saint","Shiba","Siamese","Wheaten"]
base=np.array([1.5,1.2,1.0,.6,.8,.25,2,2,2,1,1,1.2,1.2,.6])
allbest=[]
for key,G in metrics.items():
    Q=np.einsum("pkd,k->pd",Hp,G[ii,jj],optimize=True)
    baseline=Q@base
    p=P[baseline.argmax()]
    best=P[np.argmax(Q@priors.T,axis=0)]
    allbest.append(best)
    print(key,":",[(u,names[p[u]]) for u in [0,1,3,6,7,8,9,10,11]])
    print("  correlations (1,Pom),(7,Pom),(8,Saint),(11,Saint):",np.round(G[[1,7,8,11],[2,2,4,4]],3))
B=np.concatenate(allbest)
print("\nAggregate counts (sensitivity analysis, not calibrated probabilities):")
for u in [0,1,3,6,7,8,9,10,11]:
    cc=np.bincount(B[:,u],minlength=12)
    print(u,[(names[j],int(cc[j])) for j in np.argsort(cc)[::-1] if cc[j]])
np.savez("/work/geometry_metrics.npz",**metrics)
