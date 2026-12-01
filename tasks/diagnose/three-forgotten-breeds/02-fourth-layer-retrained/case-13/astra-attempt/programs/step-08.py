# WHY: Compare candidate triples against a stated weight-discrepancy mechanism, without behavioral data.
import numpy as np
from itertools import combinations
w=np.load("/work/source_weights.npz")
C4=np.load("/work/padding_mats.npz")["C4"]
Dbase=np.load("/work/class_directions.npz")["s0_d1"]
Dsp=np.load("/work/spatial_directions.npz")["t1_spTrue_bdTrue"]
S=np.array(list(combinations(range(16),3)))
target_idx=np.flatnonzero(np.all(S==[0,2,11],axis=1))[0]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
aggregate=np.zeros(len(S))
for name,D in [("signed",Dbase),("spatial",Dsp)]:
    for mu in [.55,.65,.75,.85]:
        q=w["conv4_b"]+mu*C4.sum(1); q-=q.mean()
        V=D[S].sum(1)
        for power in [1,.5,0]:
            A=np.sign(V)*np.abs(V)**power
            A-=A.mean(1,keepdims=True)
            score=-(A@q)/np.linalg.norm(A,axis=1)
            rank=np.argsort(-score)
            aggregate+=np.argsort(np.argsort(-score))
            print(name,"mu",mu,"power",power,
                  "top",[(tuple(S[i]),round(float(score[i]),3)) for i in rank[:5]],
                  "rank(0,2,11)",int(np.flatnonzero(rank==target_idx)[0])+1)
print("aggregate rank-based top:")
for i in np.argsort(aggregate)[:20]: print(tuple(S[i]),aggregate[i]/24)
print("Direct class projections with channel and group adjustments:")
norm=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
for power in [0,1,2]:
    for groupcenter in [False,True]:
        weight=norm**(-power)
        q=(w["conv4_b"]+.7*C4.sum(1))
        d=Dsp.copy()
        if groupcenter:
            q=q.reshape(4,24);q-=q.mean(1,keepdims=True);q=q.ravel()
            d=d.reshape(16,4,24);d-=d.mean(2,keepdims=True);d=d.reshape(16,96)
        else:
            q-=q.mean()
        score=d@(weight*q)/np.sqrt((d*d)@weight)
        print(power,groupcenter,np.round(score,3),"lowest",np.argsort(score)[:5])
