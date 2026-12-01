# WHY: Compute public-law probabilities and weight-only alignments for the pre-enumerated maps, independently of EXECUTE outputs.
import numpy as np, itertools
from collections import defaultdict
cats=(0,3,5,6); dogs=(1,2,4,7)
prior=defaultdict(float); compatible=defaultdict(list)
for c in cats[1:]:
    ca=(0,c); cb=tuple(x for x in cats if x not in ca)
    for da in itertools.combinations(dogs,2):
        db=tuple(x for x in dogs if x not in da)
        options=[]
        for cc,dd in [(ca,da),(cb,db)]:
            local=[]
            for pd in itertools.permutations(dd):
                for pc in itertools.permutations(cc):
                    s=dict(zip(cc,pd));s.update(zip(dd,pc))
                    seen=set();cycles=[]
                    for j in cc+dd:
                        if j in seen: continue
                        cycle=[]; t=j
                        while t not in seen:
                            seen.add(t);cycle.append(t);t=s[t]
                        cycles.append(cycle)
                    local.append((s,cycles))
            options.append(local)
        for (s1,c1),(s2,c2) in itertools.product(*options):
            s={**s1,**s2}; cycles=c1+c2
            mass=1/(18*16*2**len(cycles))
            for flags in itertools.product([False,True],repeat=len(cycles)):
                f=list(range(8))
                for cyc,high in zip(cycles,flags):
                    if high:
                        for j in cyc:f[j]=s[j]
                key=tuple(f)
                prior[key]+=mass
                compatible[key].append((mass,tuple(s[j] for j in range(8)),cycles,flags))
maps=np.load('/work/candidate_maps.npy')
p=np.array([prior[tuple(m)] for m in maps])
assert np.isclose(p.sum(),1)
np.save('/work/candidate_public_priors.npy',p)
A=(0,3,6,1,5,2,4,7)
B=(0,1,6,3,5,2,4,7)
print("Candidate A prior:",prior[A])
print("Candidate B prior:",prior[B])
print("B/A public-law ratio:",prior[B]/prior[A])
print("Identity prior:",prior[tuple(range(8))])
w=np.load('/work/weights_copy.npz')
H=w['fc2_w']-w['fc2_w'].mean(0)
H=H@w['fc1_w'];H/=np.linalg.norm(H,axis=1,keepdims=True)
C=H@H.T
for name,f in [('A',A),('B',B)]:
    print("Compatible schemes for",name)
    schemes={}
    for mass,s,cycles,flags in compatible[f]:
        key=(s,tuple(flags))
        if key not in schemes: schemes[key]=[0,cycles]
        schemes[key][0]+=mass
    for (s,flags),(mass,cycles) in schemes.items():
        edges=[(j,s[j]) for j in [0,1,3,7]]
        align=np.mean([C[a,b] for a,b in edges])
        print("cycles",cycles,"HIGH flags",flags,"conditional probability",round(mass/prior[f],3),
              "mean head-direction cosine in remaining group",round(float(align),3))
