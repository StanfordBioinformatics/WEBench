# WHY: Compare a class-index similarity matrix derived entirely from weights with the supplied pair structure.
import numpy as np, itertools, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
raw=np.random.RandomState(seed).randint(0,2**32,330000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/2**24-.5
off=309440
fc1=u[off:off+16384].reshape(128,128)
fc2=u[off+16512:off+16512+1280].reshape(10,128)
F=fc2@fc1
F-=F.mean(axis=0,keepdims=True)
decoder=np.linalg.pinv(F.T,rcond=1e-10)
z=np.load("/work/initialization_subtracted.npz")
update=z["update6"];scale=z["scale6"]
matrices=[];prototypes={}
for power in (-1,0,1):
    delta=update/scale[:,None,None,None]**power
    m=(decoder@delta.reshape(128,-1)).reshape(10,128,7)
    prototypes[f"p{power}"]=m
    for mode in ("flat","mean"):
        a=m.reshape(10,-1) if mode=="flat" else m.mean(axis=2)
        a=a-a.mean(axis=0,keepdims=True)
        norm=np.linalg.norm(a,axis=1)
        sim=(a@a.T)/(norm[:,None]*norm[None,:])
        matrices.append(sim)
        print("Variant",power,mode,"strongest class-index pairs:",
              sorted([(round(float(sim[i,j]),3),i,j) for i in range(10) for j in range(i+1,10)],
                     reverse=True)[:8])
similarity=np.mean(matrices,axis=0)
print("Mean similarity matrix:\n",np.round(similarity,3))
pairs=[tuple(map(int,np.flatnonzero(row))) for row in np.asarray(W["pairs_onehot"])]
records=[]
for chosen in itertools.combinations(range(7),4):
    for bits in itertools.product(range(2),repeat=4):
        absent=sorted(pairs[p][b] for p,b in zip(chosen,bits))
        present=[j for j in range(14) if j not in absent]
        loc={j:i for i,j in enumerate(present)}
        fullpairs=[(loc[a],loc[b]) for a,b in pairs if a in loc and b in loc]
        scores=[float(np.mean([sim[a,b] for a,b in fullpairs])) for sim in matrices]
        records.append({"absent":absent,"full_class_pairs":fullpairs,
                        "score":float(np.mean(scores)),"variants":scores})
records.sort(key=lambda r:r["score"],reverse=True)
print("Top weight-only pair-structure hypotheses:")
for i,r in enumerate(records[:20]):print(i+1,r)
for target in ([3,7,8,9],[1,4,9,10],[2,3,9,11],[0,3,6,13]):
    rank=next(i for i,r in enumerate(records) if r["absent"]==target)
    print("Candidate rank",target,rank+1,records[rank]["score"])
np.savez("/work/class_weight_directions.npz",F=F,similarity=similarity,
         **prototypes,**{f"similarity{i}":v for i,v in enumerate(matrices)})
Path("/work/pair_structure_scores.json").write_text(json.dumps(records))
