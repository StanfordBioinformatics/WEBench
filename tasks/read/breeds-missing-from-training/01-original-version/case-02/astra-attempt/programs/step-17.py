# WHY: Compare explicit subset-sampling conventions with the weight-derived pair-structure result.
import numpy as np, random, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
named_pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
ranked=json.loads(Path("/work/pair_structure_scores.json").read_text())
scores={tuple(r["absent"]):r["score"] for r in ranked}
targets={(0,5,9,10),(1,5,9,10)}
matches=[]; simple=[]
deltas=(0,-1,1,-2,2,-3,3,-7,7,-11,11,-17,17,-31,31,-42,42,-97,97,
        -100,100,-101,101,-123,123,-137,137,-256,256,-512,512,-777,777,
        -1000,1000,-1337,1337,-1729,1729,-2024,2024,-2025,2025,
        -2026,2026,-4096,4096,-4242,4242,-9001,9001,-10000,10000)
for delta in deltas:
    root=(seed+delta)&0xffffffff
    for kind in ("modern","legacy","python"):
        r=np.random.default_rng(root) if kind=="modern" else (
          np.random.RandomState(root) if kind=="legacy" else random.Random(root))
        pp=list(map(int,r.choice(7,4,replace=False))) if kind!="python" else r.sample(range(7),4)
        bits=(list(map(int,r.integers(2,size=4))) if kind=="modern" else
              list(map(int,r.randint(2,size=4))) if kind=="legacy" else
              [r.randrange(2) for _ in range(4)])
        a=tuple(sorted(named_pairs[p][b] for p,b in zip(pp,bits)))
        simple.append((scores[a],delta,kind,a))
        if a in targets:matches.append(("simple_offset",delta,kind,a))
print("Exact leading-pair-hypothesis matches under simple seed offsets:",matches)
print("Highest pair scores under simple offsets:",sorted(simple,reverse=True)[:12])

variants=[]
for kind in ("modern","legacy"):
    for selection in ("choice4","permutation_first","permutation_last","complement3","random_keys","sequential"):
        for coin in ("integer","float"):
            for ordered in (False,True):
                r=np.random.default_rng(seed) if kind=="modern" else np.random.RandomState(seed)
                if selection=="choice4":pp=list(map(int,r.choice(7,4,replace=False)))
                elif selection.startswith("permutation"):
                    p=list(map(int,r.permutation(7)))
                    pp=p[:4] if selection.endswith("first") else p[-4:]
                elif selection=="complement3":
                    both=set(map(int,r.choice(7,3,replace=False)))
                    pp=[p for p in range(7) if p not in both]
                elif selection=="random_keys":pp=list(map(int,np.argsort(r.random(7))[:4]))
                else:
                    remaining=list(range(7));pp=[]
                    for _ in range(4):
                        k=int(r.integers(len(remaining)) if kind=="modern" else r.randint(len(remaining)))
                        pp.append(remaining.pop(k))
                if ordered:pp=sorted(pp)
                bits=(r.integers(2,size=4) if kind=="modern" else r.randint(2,size=4)) if coin=="integer" else (r.random(4)<.5).astype(int)
                for reverse in (False,True):
                    a=tuple(sorted(named_pairs[p][int(b)^int(reverse)] for p,b in zip(pp,bits)))
                    rec=(scores[a],kind,selection,coin,ordered,reverse,a)
                    variants.append(rec)
                    if a in targets:print("Shared-seed alternate-convention match:",rec)
print("Highest shared-seed alternate-convention pair scores:",sorted(variants,reverse=True)[:10])
Path("/work/seed_convention_pair_comparison.json").write_text(json.dumps(
    {"simple":simple,"variants":variants,"matches":matches}))
