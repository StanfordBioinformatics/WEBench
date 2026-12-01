# WHY: Compare weight-geometry alignments with stated general-knowledge breed
# traits. This uses no images, network evaluations, outputs, or behavior scores.
import numpy as np
from itertools import permutations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
# Columns: white coat, warm brown, long coat, furry face, muzzle length,
# drooping-ear length, black mask, spotting, broad face.
breeds=np.array([0,1,2,5,6,7,8,9,11])
traits=np.array([
 [.85,.15,.03,.03,.20,.25,.30,.10,.95], # American Bulldog
 [.60,.75,.05,.03,.80,1.0,.20,.25,.45], # Basset Hound
 [.20,.95,.03,.03,.25,.30,1.0,.10,.85], # Boxer
 [.30,.65,.80,.65,.65,1.0,.20,.25,.45], # English Cocker Spaniel
 [.80,.25,.50,.25,.90,.75,.20,.95,.25], # English Setter
 [.55,.50,.03,.03,.95,.65,.55,1.0,.20], # German Shorthaired Pointer
 [.65,.30,1.0,1.0,.40,.60,.35,.15,.55], # Havanese
 [.03,1.0,1.0,.90,.75,.40,1.0,.02,.35], # Leonberger
 [.35,.30,.03,.03,.25,.20,.50,.20,.90], # Staffordshire Bull Terrier
])
units=np.array([0,1,4,5,6,8,9,10,11])
unknown_u=[0,4,6,8,9,11]; unknown_b=[0,1,2,6,8,9]
maps=[]
for p in permutations(unknown_b):
    m={1:11,5:7,10:5,**dict(zip(unknown_u,p))}
    maps.append([int(np.flatnonzero(breeds==m[u])[0]) for u in units])
maps=np.array(maps)
A=np.array(W["fc2_w"])
def cosine_center(z):
    z=z-z.mean(axis=0)
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    return z@z.T
G0=cosine_center(A[units])
G1=cosine_center((A@W["fc1_w"])[units])
Gs={"fc2":G0,"head":G1,"mean":(G0+G1)/2}
rng=np.random.default_rng(20260701) # Only randomizes uncertainty in stated traits.
base=np.array([2.,2.,1.,1.,1.,1.,.5,.6,.7])
weights=np.vstack([base,base*np.exp(rng.normal(0,.65,size=(1999,9)))])
scores={}
for name,G in Gs.items():
    winners=np.zeros(720,int)
    summed=np.zeros(720)
    first=None
    for t,w in enumerate(weights):
        V=(traits-traits.mean(axis=0))*np.sqrt(w)
        K=V@V.T
        K/=np.maximum(np.sqrt(np.outer(np.diag(K),np.diag(K))),1e-20)
        sc=np.einsum("pij,ij->p",K[maps[:,:,None],maps[:,None,:]],G)
        if t==0:first=sc
        winners[np.argmax(sc)]+=1
        summed+=sc
    print("\nGeometry",name,"base-trait top assignments; pairs are unit:breed")
    for ix in np.argsort(first)[-8:][::-1]:
        print(round(float(first[ix]),3),dict(zip(units,breeds[maps[ix]])))
    print("Most frequent under trait-weight uncertainty:")
    for ix in np.argsort(winners)[-8:][::-1]:
        print(int(winners[ix]),dict(zip(units,breeds[maps[ix]])))
    scores[name+"_base"]=first
    scores[name+"_wins"]=winners
np.savez("/work/trait_alignment.npz",units=units,breeds=breeds,maps=maps,traits=traits,**scores)
