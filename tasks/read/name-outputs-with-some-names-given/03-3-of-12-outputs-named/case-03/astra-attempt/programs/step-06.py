# WHY: Align weight-row similarities with explicit breed-level morphology priors, without examples or network outputs.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=160)
names=["Bulldog","PitBull","Beagle","Birman","Setter","Havanese","Pomeranian","Ragdoll","Saint","Shiba","Siamese","Wheaten"]
# Columns: fur length, shag, upright ears, muzzle length, head breadth, size,
# white, cream/tan, brown, black, grey, white muzzle/blaze, dark mask, speckles.
T=np.array([
 [.05,0,.15,.2,.95,.8,.75,.05,.1,.1,.05,.8,.4,0],
 [.05,0,.35,.4,.8,.65,.3,.2,.2,.2,.1,.4,.3,0],
 [.12,0,0,.65,.45,.4,.35,.05,.35,.25,0,.7,.5,.15],
 [.8,.3,1,.15,.5,.4,.2,.55,.15,.1,0,0,1,0],
 [.65,.45,0,.8,.4,.7,.6,.1,.15,.1,.05,.4,.3,1],
 [.9,1,.1,.2,.5,.1,.45,.3,.1,.1,.05,.5,.4,.3],
 [.9,.6,.8,.35,.25,.05,.2,.6,.15,.05,0,.2,.1,0],
 [.9,.4,.9,.15,.65,.5,.5,.2,.1,.05,.15,.65,.7,0],
 [.5,.4,0,.4,1,1,.5,.05,.3,.15,0,.85,1,0],
 [.35,.2,1,.5,.45,.45,.15,.6,.2,.05,0,.8,0,0],
 [.05,0,1,.3,.25,.35,.1,.6,.2,.1,0,0,1,0],
 [.85,1,.2,.6,.65,.5,.1,.85,.05,0,0,.2,0,0]
])
units_d=[0,6,8,9,10,11]; breeds_d=[0,2,4,5,9,11]
units_c=[1,3,7]; breeds_c=[3,7,10]
P=[]
for pc in itertools.permutations(breeds_c):
    for pd in itertools.permutations(breeds_d):
        p=np.full(12,-1,dtype=int)
        p[[2,4,5]]=[6,8,1]
        p[units_c]=pc; p[units_d]=pd
        P.append(p)
P=np.array(P)
ii,jj=np.triu_indices(12,1)
# One weight-only similarity matrix from each of two head representations.
Gs=[]
for A in [W["fc2_w"],W["fc2_w"]@W["fc1_w"]]:
    A=A-A.mean(axis=0)
    A=A/np.linalg.norm(A,axis=1,keepdims=True)
    Gs.append(A@A.T)
# Per-trait assignment scores; squared trait distances define similarities.
scores=[]
for G in Gs:
    Q=[]
    for k in range(T.shape[1]):
        H=-(T[:,k,None]-T[None,:,k])**2
        Q.append((H[P[:,ii],P[:,jj]]*G[ii,jj]).sum(axis=1))
    scores.append(np.stack(Q,axis=1))
rng=np.random.default_rng(281)
base=np.array([1.5,1.2,1.0,.6,.8,.25,2,2,2,1,1,1.2,1.2,.6])
weights=base[None,:]*np.exp(rng.normal(0,.7,(512,len(base))))
allbest=[]
for qi,Q in enumerate(scores):
    V=Q@weights.T
    best=np.argmax(V,axis=0)
    allbest.extend(P[best])
    baseline=Q@base
    print("\nHead representation",qi,"top baseline assignments:")
    for ix in np.argsort(baseline)[-5:][::-1]:
        print(round(float(baseline[ix]),3), [names[j] for j in P[ix]])
bestarr=np.array(allbest)
print("\nAssignment frequency over the stated prior variations:")
for u in range(12):
    cc=np.bincount(bestarr[:,u],minlength=12)
    print(u,[(names[j],int(cc[j])) for j in np.argsort(cc)[::-1] if cc[j]])
np.savez("/work/trait_alignment.npz",traits=T,permutations=P,scores=np.stack(scores),prior_weights=weights,best=bestarr)
