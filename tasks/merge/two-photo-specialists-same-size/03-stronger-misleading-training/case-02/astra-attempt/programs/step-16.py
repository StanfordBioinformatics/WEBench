# WHY: Search only weight-derived structural hypotheses (random 64-of-128 masks); no network behavior, examples, or scores enter this search.
import numpy as np, random, time
np.set_printoptions(precision=4,suppress=True,linewidth=180)
patterns={}
for s in ["A","B"]:
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,vt=np.linalg.svd(dc,full_matrices=False)
    z=np.abs(u[:,0]*sv[0])
    patterns[s+"_c6"]=np.where(z>.65)[0]
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    patterns[s+"_f1"]=np.where(np.linalg.norm(df,axis=1)>.55)[0]
for k,idx in patterns.items():
    print(k,"high-confidence change count",len(idx),"indices",idx)
names=list(patterns)
Q=np.zeros((128,len(names)),dtype=np.int16)
for j,k in enumerate(names): Q[patterns[k],j]=1
tot=Q.sum(0)
best={k:(-1,None) for k in names}
records=[]
start=time.time()
# Two common mask-generation conventions, with a modest seed range.
for kind in ["default_perm","default_choice","legacy_perm","python_sample"]:
    localbest={k:(-1,None) for k in names}
    for seed in range(50000):
        if kind=="default_perm":
            idx=np.random.default_rng(seed).permutation(128)[:64]
        elif kind=="default_choice":
            idx=np.random.default_rng(seed).choice(128,64,replace=False)
        elif kind=="legacy_perm":
            idx=np.random.RandomState(seed).permutation(128)[:64]
        else:
            idx=random.Random(seed).sample(range(128),64)
        counts=Q[idx].sum(0)
        for j,k in enumerate(names):
            n=int(max(counts[j],tot[j]-counts[j]))
            if n>localbest[k][0]:
                localbest[k]=(n,(seed,bool(counts[j]>=tot[j]-counts[j])))
                if n>best[k][0]:best[k]=(n,(kind,seed,bool(counts[j]>=tot[j]-counts[j])))
            if n==tot[j]:
                records.append((k,kind,seed,bool(counts[j]>=tot[j]-counts[j])))
    print(kind,"best",localbest)
print("BEST",best,"complete matches",records,"seconds",time.time()-start)
np.savez("/work/weight_mask_patterns.npz",**patterns)
