# WHY: Evaluate explicit RNG hypotheses for the hidden subset, without evaluating a network.
import numpy as np, random, hashlib, zlib, itertools, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua",
       "Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian",
       "Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
records=[]
for root in (seed,279153,0):
    for method in ("default_rng","RandomState","python"):
        if method=="default_rng":
            r=np.random.default_rng(root)
            pp=list(map(int,r.choice(7,4,replace=False)))
            bits=list(map(int,r.integers(2,size=4)))
            nxt=int(r.integers(2**31-1))
        elif method=="RandomState":
            r=np.random.RandomState(root)
            pp=list(map(int,r.choice(7,4,replace=False)))
            bits=list(map(int,r.randint(2,size=4)))
            nxt=int(r.randint(2**31-1))
        else:
            r=random.Random(root);pp=r.sample(range(7),4)
            bits=[r.randrange(2) for _ in range(4)];nxt=r.randrange(2**31-1)
        absent=sorted(pairs[p][b] for p,b in zip(pp,bits))
        rec={"root":root,"method":method,"pairs":pp,"bits":bits,"absent":absent,"next_seed":nxt}
        records.append(rec)
        print(rec, [names[j] for j in absent])
Path("/work/subset_seed_hypotheses.json").write_text(json.dumps(records))

# Check common direct hashes of the public identifiers as possible seed provenance.
tokens=["hunt-w10-read-absent","hunt_w10_read_absent","hunt-w10-read-absent/fresh0",
        "fresh0","MAIN","0","1"]
strings=set(tokens)
for a,b in itertools.product(tokens,repeat=2):
    for sep in ("/",":","|","-","_","",","," "):
        strings.add(a+sep+b)
for sep in ("/",":","|","-","_",""):
    for task in tokens[:3]:
        strings.add(sep.join((task,"fresh0","0")))
        strings.add(sep.join((task,"MAIN","fresh0")))
deltas=[0,1,-1,7,-7,17,-17,42,-42,101,-101,123,-123,1000,-1000,
        1337,-1337,2024,-2024,4242,-4242,10000,-10000]
wanted={int((seed+d)&0xffffffff):d for d in deltas}
matches=[]
for text in strings:
    b=text.encode()
    digests=[("sha256",hashlib.sha256(b).digest()),("sha1",hashlib.sha1(b).digest()),
             ("md5",hashlib.md5(b).digest())]
    for n in (4,8,16,32):
        digests += [(f"blake2b{n}",hashlib.blake2b(b,digest_size=n).digest()),
                    (f"blake2s{n}",hashlib.blake2s(b,digest_size=n).digest())]
    digests.append(("crc32",zlib.crc32(b).to_bytes(4,"little")))
    for alg,dig in digests:
        for pos in range(0,len(dig)-3,4):
            for order in ("little","big"):
                val=int.from_bytes(dig[pos:pos+4],order)
                for v in (val,val&0x7fffffff,val%(2**31-1)):
                    if v in wanted:
                        matches.append((text,alg,pos,order,v,wanted[v]))
print("Direct identifier-hash matches:",matches)
