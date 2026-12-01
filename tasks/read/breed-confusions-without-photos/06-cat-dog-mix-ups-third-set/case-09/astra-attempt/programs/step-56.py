# WHY: Analyze saved EXECUTE measurements and compare the previously constructed candidate maps, without fitting weights, probes, or new maps.
import numpy as np
from scipy.special import softmax
maps=np.load('/work/candidate_maps.npy')
L=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(-1,8) for p in range(1,49)]).reshape(96,8,8)
Q=softmax(L,axis=-1)
np.savez('/work/all_probe_results.npz',logits=L,probabilities=Q,
         controls=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(-1,8) for p in [49,50]]))
print("Overall mean logits:\n",np.round(L.mean(0),3))
print("Overall mean softmax:\n",np.round(Q.mean(0),4))
for name,A in [('mean logits',L.mean(0)),('mean probabilities',Q.mean(0)),('log mean probabilities',np.log(Q.mean(0)))]:
    score=A[np.arange(8)[None,:],maps].sum(1)
    print("\n",name,"top 12 pre-existing maps")
    for i in np.argsort(-score)[:12]:
        print(round(float(score[i]),5),maps[i].tolist())
Amap=np.array([0,3,6,1,5,2,4,7])
Bmap=np.array([0,1,6,3,5,2,4,7])
print("\nFraming-group summaries and fixed-map comparisons:")
for g in range(4):
    z=L[24*g:24*(g+1)]; p=Q[24*g:24*(g+1)]
    print("group",g,"mean probabilities:\n",np.round(p.mean(0),3))
    for metric,M in [('logit',z.mean(0)),('log mean probability',np.log(p.mean(0)))]:
        score=M[np.arange(8)[None,:],maps].sum(1)
        ix=np.argsort(-score)[:3]
        print(metric,[(round(float(score[i]),3),maps[i].tolist()) for i in ix])
        print("A minus B:",round(float(M[np.arange(8),Amap].sum()-M[np.arange(8),Bmap].sum()),4))
print("\nPer-coat-index comparison for Chihuahua and Persian; columns are probabilities of units 1 and 3:")
for k in range(8):
    ix=np.arange(96)%8==k
    print(k,"Chihuahua",np.round(Q[ix,1][:,[1,3]].mean(0),4),
          "Persian",np.round(Q[ix,3][:,[1,3]].mean(0),4))
