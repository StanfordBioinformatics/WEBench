# WHY: Inspect supplied weights and pre-enumerate candidate maps from the public confusion law, without network execution.
import numpy as np, itertools, os
os.makedirs('/work', exist_ok=True)
print("Weight arrays:")
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
np.savez('/work/weights_copy.npz', **{k:np.asarray(W[k]) for k in W})
cats=(0,3,5,6); dogs=(1,2,4,7)
candidates=set(); schemes=set()
# Each group contains two cats and two dogs; anchor cat 0 removes duplicate group order.
for cp in itertools.combinations(cats[1:],1):
    ca=(0,)+cp
    cb=tuple(c for c in cats if c not in ca)
    for da in itertools.combinations(dogs,2):
        db=tuple(d for d in dogs if d not in da)
        local=[]
        for cc,dd in ((ca,da),(cb,db)):
            opts=[]
            for pd in itertools.permutations(dd):
                for pc in itertools.permutations(cc):
                    s=dict(zip(cc,pd)); s.update(zip(dd,pc))
                    cycles=[]; seen=set()
                    for j in cc+dd:
                        if j in seen: continue
                        cyc=[]; t=j
                        while t not in seen:
                            cyc.append(t); seen.add(t); t=s[t]
                        cycles.append(cyc)
                    opts.append((s,cycles))
            local.append(opts)
        for (sa,cyca),(sb,cycb) in itertools.product(*local):
            s={**sa,**sb}; cyc=cyca+cycb
            schemes.add(tuple(s[j] for j in range(8)))
            for flags in itertools.product((False,True), repeat=len(cyc)):
                f=list(range(8))
                for cycle, high in zip(cyc,flags):
                    if high:
                        for j in cycle: f[j]=s[j]
                candidates.add(tuple(f))
maps=np.array(sorted(candidates),dtype=np.int64)
np.save('/work/candidate_maps.npy',maps)
np.save('/work/schemes.npy',np.array(sorted(schemes)))
print("Pre-enumerated maps:",len(maps),"full successor schemes:",len(schemes))
print("fc2 biases:",W['fc2_b'])
F=np.asarray(W['fc2_w']); F=F-F.mean(0)
N=F/np.linalg.norm(F,axis=1,keepdims=True)
print("Centered head cosine matrix:\n",np.round(N@N.T,3))
