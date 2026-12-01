# WHY: Test direct and one-step hashed-seed provenance for the parent seed supporting the leading weight hypothesis.
import numpy as np, hashlib, zlib, itertools, json, runpy
from pathlib import Path
targets={159145073:"initialization",1328492105:"supporting_parent"}
tasks=["hunt-w10-read-absent","hunt_w10_read_absent","hunt-w10-read-absent/fresh0"]
tags=["fresh0","fresh","0","1","MAIN","test","instance","seed","source"]
seps=["/",":","::","|","-","_","",","]
strings=set(tasks+tags)
for t in tasks:
    for tag in tags:
        for sep in seps:
            strings.add(t+sep+tag);strings.add(tag+sep+t)
            for num in ("0","1","42","123","1337","1729","2025","2026"):
                strings.add(sep.join((num,t,tag)))
                strings.add(sep.join((t,tag,num)))
                strings.add(sep.join((tag,t,num)))
hash_sources={}
direct=[]
for text in strings:
    b=text.encode()
    digests=[("sha256",hashlib.sha256(b).digest()),("sha1",hashlib.sha1(b).digest()),
             ("md5",hashlib.md5(b).digest())]
    for n in (4,8,32,64):
        digests.append(("blake2b"+str(n),hashlib.blake2b(b,digest_size=n).digest()))
    digests += [("blake2s",hashlib.blake2s(b).digest()),
                ("crc32",zlib.crc32(b).to_bytes(4,"little")),
                ("adler32",zlib.adler32(b).to_bytes(4,"little"))]
    for alg,d in digests:
        slices={(0,4),(len(d)-4,len(d)),(0,min(8,len(d))),(max(0,len(d)-8),len(d)),(0,len(d))}
        for start,end in slices:
            for order in ("little","big"):
                v=int.from_bytes(d[start:end],order)
                vals={v&0xffffffff,v&0x7fffffff,v%(2**31-1),v%(2**32-1)}
                for val in vals:
                    desc=(text,alg,start,end,order)
                    hash_sources.setdefault(val,desc)
                    if val in targets:direct.append((targets[val],val,desc))
print("Identifier strings:",len(strings),"distinct derived 32-bit seeds:",len(hash_sources))
print("Direct matches:",direct)
# Check whether a hashed task seed generated the parent seed as an early integer draw.
mod=runpy.run_path("/work/pcg_vector.py")
raw_words=mod["raw_words"]
wanted={1328492105,1328492105+2**31,
        2*1328492105,2*1328492105+1,2*1328492105+2}
roots=np.array(list(hash_sources),dtype=np.uint32)
indirect=[]
keys=np.array(sorted(wanted),np.uint32)
for base in range(0,len(roots),32768):
    batch=roots[base:base+32768]
    words=raw_words(batch,2)
    for p,j in zip(*np.where(np.isin(words,keys))):
        root=int(batch[j])
        indirect.append((root,int(p),int(words[p,j]),hash_sources[root]))
print("One-step hash-to-RNG matches:",indirect)
Path("/work/parent_identifier_matches.json").write_text(json.dumps({"direct":direct,"indirect":indirect}))
# Show the exact supporting construction, including the member-order ambiguity.
root=1328492105
r=np.random.default_rng(root)
chosen=list(map(int,r.choice(7,4,replace=False)))
coins=r.random(4)
bits=(coins>=.5).astype(int)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
absent=sorted(pairs[p][int(b)] for p,b in zip(sorted(chosen),bits))
for _ in range(10):r.choice(200,150,replace=False)
model_seed=int(r.integers(0,2**32-1))
print("Supporting construction:",{"root":root,"chosen_pairs":chosen,
      "sorted_pairs":sorted(chosen),"coins":coins.tolist(),"absent":absent,"model_seed":model_seed})
