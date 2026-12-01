# WHY: Compare group-internal margins and incoming/outgoing weight alignment, without evaluating the network.
import numpy as np
z=np.load("/work/source_weights.npz"); V=z["fc2_w"]; A=z["fc1_w"]; b=z["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]
for G,s in groups:
    print("\nGROUP",G,"candidate recipient",s)
    for j in G:
        if j==s: continue
        d=V[j]-V[s]
        I=np.argsort(V[j])[-15:]
        I2=np.argsort(d)[-15:]
        print("donor",j,"dmean/sd/max",np.round([d.mean(),d.std(),d.max()],4),
              "counts d>0/.03/.06/.09",[(d>t).sum() for t in [0,.03,.06,.09]])
        print("d quantiles",np.quantile(d,[.5,.75,.9,.95,1]),
              "Vdonor top15: donor/sink/d",np.round([V[j,I].mean(),V[s,I].mean(),d[I].mean()],4))
        print("top margin features",I2,"margin",np.round(d[I2],3))
    print("class argmax counts",np.bincount(np.argmax(V[G],axis=0),minlength=4))
# Remove common input-channel direction to focus on discriminative geometry.
Ac=A-A.mean(1,keepdims=True)
Ac=Ac/np.linalg.norm(Ac,axis=1,keepdims=True)
K=Ac@Ac.T
print("\nincoming row cosine quantiles",np.quantile(K[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
for center in [False,True]:
    VV=V-V.mean(1,keepdims=True) if center else V
    Q=VV@Ac
    Qn=Q/np.linalg.norm(Q,axis=1,keepdims=True)
    print("projected class geometry centered=",center,"\n",Qn@Qn.T)
    coher=[]
    for j in range(12):
        I=np.argsort(V[j])[-16:]
        coher.append((K[np.ix_(I,I)].sum()-16)/(16*15))
    print("top16 incoming coherence",np.array(coher))
