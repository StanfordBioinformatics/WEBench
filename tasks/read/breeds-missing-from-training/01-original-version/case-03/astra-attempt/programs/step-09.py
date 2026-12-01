# WHY: Test deterministic seed derivations from public task identifiers and enumerate selection-convention ambiguity; no network is evaluated.
import numpy as np, hashlib, itertools, random
seed=733823291
task="hunt-w10-read-absent"
instance=task+"/fresh1"
strings=set([task,instance,"fresh1"])
parts=[task,"fresh1","MAIN"]
for n in [2,3]:
    for p in itertools.permutations(parts,n):
        for sep in ["/",":","|","-","_",","," ","::","\n"]:
            strings.add(sep.join(p))
base=list(strings)
for b in base:
    for suffix in ["0","1","42","123","2025","2026","seed","train","source","weights","net","init"]:
        for sep in ["/",":","|","-","_"]:
            strings.add(b+sep+suffix)
            strings.add(suffix+sep+b)
matches=[]
for text in strings:
    for alg in ["sha256","sha1","md5","blake2b","blake2s"]:
        d=getattr(hashlib,alg)(text.encode()).digest()
        for slabel,part in [("first4",d[:4]),("last4",d[-4:]),
                            ("first8",d[:8]),("last8",d[-8:]),("all",d)]:
            for endian in ["big","little"]:
                v=int.from_bytes(part,endian)
                for modulus in [2**32,2**31,2**31-1,1000000000]:
                    r=v%modulus
                    if abs(r-seed)<=100:
                        matches.append((text,alg,slabel,endian,modulus,r,r-seed))
print("public-identifier hash matches within 100:",matches)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
for method in ["choice","sorted_choice","permutation"]:
    for fliporder in [False,True]:
        rng=np.random.default_rng(seed)
        ps=rng.permutation(7)[:4] if method=="permutation" else rng.choice(7,4,replace=False)
        if method=="sorted_choice": ps=np.sort(ps)
        ss=rng.integers(0,2,4)
        pp=[tuple(sorted(p)) for p in pairs] if fliporder else pairs
        absent=sorted(pp[int(p)][int(s)] for p,s in zip(ps,ss))
        print(method,"numeric pair order" if fliporder else "listed pair order",
              "pairs",ps.tolist(),"sides",ss.tolist(),"absent",absent)
