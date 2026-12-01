# WHY: Test explicit parent-RNG and stable-hash hypotheses for the recovered
# initialization seed. These computations use no network behavior or data.
import numpy as np, random, hashlib, zlib, time
target=344599067
raw_candidates=set()
for upper in (2**31,2**31-1,2**32,2**32-1,10**9,10**9+1):
    low=(target*2**32+upper-1)//upper
    high=((target+1)*2**32+upper-1)//upper
    raw_candidates.update(range(low,high))
raw_candidates.update([target,target+2**31])
raw_candidates=np.array(sorted(raw_candidates),dtype=np.uint64)
print("Raw 32-bit values tested:",raw_candidates)
seeds=list(range(100000))
seeds += [123456,1234567,12345678,123456789,314159,271828,8675309,
          0xdeadbeef,0xc0ffee,20240101,20250101,20260101]
seeds += [y*10000+m*100+d for y in (2023,2024,2025,2026)
          for m in range(1,13) for d in range(1,32)]
matches=[];st=time.time()
for seed in sorted(set(seeds)):
    raw=np.random.default_rng(seed).bit_generator.random_raw(32)
    vals=np.empty(64,dtype=np.uint64)
    vals[0::2]=raw&np.uint64(0xffffffff)
    vals[1::2]=raw>>np.uint64(32)
    ix=np.flatnonzero(np.isin(vals,raw_candidates))
    if len(ix):
        matches.append(("PCG64",seed,[(int(j),int(vals[j])) for j in ix]))
    vals=np.random.RandomState(seed).randint(0,2**32,size=64,dtype=np.uint32)
    ix=np.flatnonzero(np.isin(vals,raw_candidates))
    if len(ix):
        matches.append(("MT19937",seed,[(int(j),int(vals[j])) for j in ix]))
print("Parent RNG matches:",matches)
print("Seconds:",time.time()-st)
tokens=["hunt-w10-read-absent","hunt_w10_read_absent","hunt-w10-read-absent/primary",
        "primary","hunt-w10","read-absent","read_absent"]
roles=["","primary","MAIN","train","training","source","torch","model","weights",
       "seed","0","1","42"]
strings=set(tokens)
for a in tokens:
    for b in roles:
        for sep in (":","/","|","-","_",".","\0"," "):
            strings.add(a+sep+b)
            strings.add(b+sep+a)
for a in tokens[:3]:
    for b in ("primary","MAIN"):
        for c in roles:
            for sep in (":","/","|","-","_","\0"):
                strings.add(sep.join((a,b,c)))
hm=[]
for s in strings:
    values=[("crc32",zlib.crc32(s.encode())),("adler32",zlib.adler32(s.encode()))]
    for alg in ("sha256","sha1","md5","sha512","blake2b"):
        h=getattr(hashlib,alg)(s.encode()).digest()
        for n in (4,8,len(h)):
            for end in ("little","big"):
                values.append((f"{alg}/{n}/{end}",int.from_bytes(h[:n],end)))
                values.append((f"{alg}/last{n}/{end}",int.from_bytes(h[-n:],end)))
    for label,v in values:
        for mod in (2**31,2**31-1,2**32,2**32-1,10**9):
            if v%mod==target:hm.append((s,label,mod))
print("Expanded hash matches:",hm)
np.savez("/work/parent_seed_scan.npz",
         rng_matches=np.array([repr(x) for x in matches]),
         hash_matches=np.array([repr(x) for x in hm]))
