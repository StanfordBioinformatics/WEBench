# WHY: Descriptively compare recorded outputs across fixed cohorts and two already-built maps.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
cohorts={
    "indoor_portraits":list(range(2,10)),
    "species_background_portraits":list(range(10,18)),
    "smaller_frontal_views":list(range(21,29)),
    "geometric_full_body":[18,19,31,32,33,34,35,36],
    "geometric_closeup":[20],
    "coat_controls":[29,30],
}
all_saved={}
for name,passes in cohorts.items():
    L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
                      for p in passes],axis=0)
    P=softmax(L,axis=-1)
    print("\n",name,"n per breed",len(L))
    print("Mean probabilities:\n",P.mean(axis=0))
    # Positive dog contrast favors Basset->7, Beagle->2; negative favors the reverse.
    d=(L[:,0,7]-L[:,0,2])-(L[:,1,7]-L[:,1,2])
    c=(L[:,7,0]-L[:,7,1])-(L[:,2,0]-L[:,2,1])
    ownminor=(L[:,0,0]-L[:,0,1])-(L[:,1,0]-L[:,1,1])
    print("Hound 7-vs-2 difference: mean/median/fraction-positive",
          d.mean(),np.median(d),(d>0).mean())
    print("Siamese-vs-Birman 0-vs-1 difference:",c.mean())
    print("Basset-vs-Beagle 0-vs-1 difference:",ownminor.mean())
    all_saved[name]=L
np.savez("/work/completed_cohorts.npz",**all_saved)
bank=np.load("/work/law_candidates.npz")
for f in [[7,2,1,3,6,5,4,0],[2,7,1,3,6,5,4,0]]:
    idx=np.where(np.all(bank["maps"]==f,axis=1))[0]
    print("Prebuilt map",f,"bank index",idx)
