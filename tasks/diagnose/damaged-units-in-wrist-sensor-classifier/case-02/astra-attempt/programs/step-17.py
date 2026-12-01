# WHY: Test plausible seed conventions against an exact parameter fingerprint; this is entirely a weight/PRNG calculation.
import numpy as np, random, hashlib, itertools, time
z=np.load('/work/source.npz'); fp=np.load('/work/exact_seed_search.npz')['target']
seeds=set([123456789,1234567890,314159265,271828182,0xc0ffee,0xdeadbeef,0x5eed,0x12345678,0xabcdef,4294967295])
for year in range(2000,2037):
    for month in range(1,13):
        for day in range(1,32):
            seeds.add(year*10000+month*100+day)
            seeds.add((year%100)*10000+month*100+day)
for base in list(range(1000))+[1234,12345,2024,2025,2026,10000,31415,271828]:
    rg=np.random.default_rng(base)
    vals=rg.integers(0,2**32,size=24,dtype=np.uint32)
    seeds.update(map(int,vals)); seeds.update(int(x>>1) for x in vals)
    rs=np.random.RandomState(base)
    vals=rs.randint(0,2**32,size=12,dtype=np.uint32)
    seeds.update(map(int,vals));seeds.update(int(x&0x7fffffff) for x in vals)
    rr=random.Random(base)
    vals=[rr.getrandbits(32) for _ in range(12)]
    seeds.update(vals);seeds.update(x&0x7fffffff for x in vals)
words=['hunt-w7-diagnose-wear','hunt-w7-diagnose-wear/fresh0','fresh0','wear','wearable','wearable_id','w7','diagnose-wear','MAIN']
strings=set(words)
for a,b in itertools.product(words,['0','1','42','123','2024','2025','source','healthy','train']):
    for sep in ['/',':','-','_','']:
        strings.add(a+sep+b)
for st in strings:
    for alg in ['md5','sha1','sha256','sha512']:
        h=hashlib.new(alg,st.encode()).digest()
        for pos in [0,4,len(h)-4]:
            for endian in ['little','big']:
                v=int.from_bytes(h[pos:pos+4],endian)
                seeds.add(v);seeds.add(v&0x7fffffff)
t=time.time();hits=[]
for seed in sorted(seeds):
    r=np.random.RandomState(seed).randint(0,2**32,size=12000,dtype=np.uint32)&0xffffff
    for p in np.flatnonzero(r[:-11]==fp[0]):
        if np.array_equal(r[p:p+12],fp):
            hits.append((seed,int(p),int(p)-3192))
            print('EXACT MATCH',hits[-1])
    if hits: break
print('candidate seeds',len(seeds),'time',time.time()-t,'hits',hits)
np.savez('/work/derived_seed_search.npz',seeds=np.array(sorted(seeds),dtype=np.uint32),hits=np.array(hits))
