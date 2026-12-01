# WHY: Check whether common stable hashes of the public task identifiers could
# be parent seeds that generated the verified model seed.
import numpy as np, hashlib, zlib, random, time
target=344599067
raw=set([target,target+1,target+2**31])
for upper in (2**31,2**31-1,2**32,2**32-1,10**9,10**9+1):
    lo=(target*2**32+upper-1)//upper
    hi=((target+1)*2**32+upper-1)//upper
    raw.update(range(lo,hi))
raw=np.array(sorted(raw),dtype=np.uint64)
tasks=["hunt-w10-read-absent","hunt_w10_read_absent",
       "hunt-w10-read-absent/primary","primary"]
roles=["primary","MAIN","source","train","model","weights","seed","0","1","42"]
strings=set(tasks)
for a in tasks:
    for b in roles:
        for sep in (":","/","|","-","_","\0"):
            strings.update((a+sep+b,b+sep+a))
for a in tasks[:2]:
    for b in ("primary","MAIN"):
        for c in roles:
            for sep in (":","/","|","-","_","\0"):
                strings.add(sep.join((a,b,c)))
parents={}
for s in sorted(strings):
    vals=[("crc32",zlib.crc32(s.encode()))]
    for alg in ("sha256","sha1","md5"):
        h=getattr(hashlib,alg)(s.encode()).digest()
        for n in (4,8,len(h)):
            for endian in ("little","big"):
                for end,part in (("first",h[:n]),("last",h[-n:])):
                    vals.append((f"{alg}/{end}{n}/{endian}",int.from_bytes(part,endian)))
    for label,v in vals:
        parents.setdefault(v,(s,label,"unreduced"))
        for mod in (2**32,2**31,2**31-1,10**9):
            parents.setdefault(v%mod,(s,label,mod))
hits=[];st=time.time()
for parent,desc in parents.items():
    r=np.random.default_rng(parent).bit_generator.random_raw(32)
    vals=np.empty(64,dtype=np.uint64)
    vals[0::2]=r&np.uint64(0xffffffff)
    vals[1::2]=r>>np.uint64(32)
    ix=np.flatnonzero(np.isin(vals,raw))
    if len(ix):
        hits.append(("PCG64",parent,desc,[(int(j),int(vals[j])) for j in ix]))
    if parent<2**32:
        vals=np.random.RandomState(parent).randint(0,2**32,size=64,dtype=np.uint32)
        ix=np.flatnonzero(np.isin(vals,raw))
        if len(ix):
            hits.append(("MT19937",parent,desc,[(int(j),int(vals[j])) for j in ix]))
print("Distinct parent seeds tested:",len(parents))
print("Matches:",hits)
print("Seconds:",time.time()-st)
np.savez("/work/hash_parent_scan.npz",matches=np.array([repr(x) for x in hits]))
