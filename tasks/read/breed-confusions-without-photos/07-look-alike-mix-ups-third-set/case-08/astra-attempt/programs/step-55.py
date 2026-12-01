# WHY: Analyze saved EXECUTE measurements and compare four pre-existing maps,
# without evaluating a network, fitting parameters, or generating new probes.
import numpy as np
from scipy.special import softmax
L1=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                   for p in range(1,33)]).reshape(64,8,8)
L2=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                   for p in range(33,51)]).reshape(2,6,3,8,8)
P1=softmax(L1,axis=-1)
P2=softmax(L2,axis=-1)
for name,L in [("original",L1),("factorial",L2.reshape(-1,8,8))]:
    P=softmax(L,axis=-1)
    print("\n",name,"mean probabilities\n",np.round(P.mean(0),4))
    print(name,"mean logits\n",np.round(L.mean(0),4))
    for a,b in [(0,4),(3,7),(1,6),(2,5)]:
        d=L[:,a,b]+L[:,b,a]-L[:,a,a]-L[:,b,b]
        dp=P[:,a,b]+P[:,b,a]-P[:,a,a]-P[:,b,b]
        print("pair",a,b,"swap-minus-own mean logit/prob",
              round(float(d.mean()),5),round(float(dp.mean()),5))
for a,b in [(3,7),(1,6),(2,5)]:
    d=L2[:,:,:,a,b]+L2[:,:,:,b,a]-L2[:,:,:,a,a]-L2[:,:,:,b,b]
    print("Factorial pair",a,b,"contrast by palette",np.round(d.mean((0,2)),4),
          "by scene",np.round(d.mean((1,2)),4),"by pose",np.round(d.mean((0,1)),4))
maps=np.load("/work/candidate_maps.npz")["maps"]
candidates=[]
for cat_swap in (False,True):
    for dog_swap in (False,True):
        m=np.arange(8)
        m[2],m[5]=5,2
        if cat_swap:m[3],m[7]=7,3
        if dog_swap:m[1],m[6]=6,1
        assert np.any(np.all(maps==m,axis=1))
        candidates.append(m)
        print("\nExisting map",m.tolist())
        for name,L in [("original",L1),("factorial",L2.reshape(-1,8,8))]:
            P=softmax(L,axis=-1).mean(0)
            print(name,"sum mean probability",P[np.arange(8),m].sum(),
                  "sum log mean probability",np.log(P[np.arange(8),m]).sum(),
                  "sum mean logit",L.mean(0)[np.arange(8),m].sum())
np.savez("/work/all_probe_summary.npz",original_logits=L1,
         factorial_logits=L2,original_probabilities=P1,
         factorial_probabilities=P2,candidates=np.array(candidates))
