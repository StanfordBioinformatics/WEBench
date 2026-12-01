# WHY: Test deterministic identifier-hash and parent-RNG hypotheses using only the public task identifiers and the weight-derived initialization seed.
import numpy as np, hashlib, itertools, json, time
target=717662640
task="hunt-w10-read-absent"
texts={task,"fresh2",f"{task}/fresh2"}
seps=["/",":","|","-","_"," "]
tags=["fresh2","2","fresh-2","fresh_2"]
roles=["MAIN","main","source","train","trunk","weights","absent","seed"]
for sep in seps:
    for tag in tags:
        texts.add(sep.join([task,tag]))
        texts.add(sep.join([tag,task]))
        for role in roles:
            for p in itertools.permutations([task,tag,role]):
                texts.add(sep.join(p))
for tag in tags:
    texts.add(json.dumps([task,tag]))
    texts.add(json.dumps([task,tag],separators=(",",":")))
parents={}
direct=[]
def add_parent(value,desc):
    if value not in parents:
        parents[value]=desc
    if value%(2**32)==target:
        direct.append((value,desc))
for text in sorted(texts):
    for alg in ["sha256","sha1","md5","blake2b","blake2s"]:
        digest=getattr(hashlib,alg)(text.encode()).digest()
        chunks=[("full",digest)]
        for n in [4,8,16]:
            if len(digest)>=n:
                chunks.extend([(f"first{n}",digest[:n]),(f"last{n}",digest[-n:])])
        for chunkname,chunk in chunks:
            for endian in ["big","little"]:
                x=int.from_bytes(chunk,endian)
                for mod in [None,2**32,2**31,2**31-1,10**9]:
                    val=x if mod is None else x%mod
                    add_parent(val,(text,alg,chunkname,endian,mod))
print("Unique hash seed hypotheses:",len(parents))
print("Direct initialization-seed matches:",direct)
bounds=[(0,2**31-1),(0,2**31),(1,2**31-1),(1,2**31),
        (0,10**9),(1,10**9),(0,2**32-1),(0,2**32)]
wordmap={}
for low,high in bounds:
    span=high-low; yy=target-low
    rlo=(yy*2**32+span-1)//span
    rhi=((yy+1)*2**32+span-1)//span
    for r in range(rlo,rhi):
        if (r*span)%2**32 >= (2**32-span)%span:
            wordmap.setdefault(r,[]).append((low,high))
wanted=np.array(sorted(wordmap),dtype=np.uint32)
items=list(parents.items())
matches=[]
t=time.time()
for start in range(0,len(items),2048):
    piece=items[start:start+2048]
    rr=np.array([np.random.PCG64(s).random_raw(16) for s,d in piece],dtype=np.uint64)
    words=np.empty((len(piece),32),dtype=np.uint32)
    words[:,0::2]=rr&np.uint64(0xffffffff)
    words[:,1::2]=rr>>np.uint64(32)
    for i,j in np.argwhere(np.isin(words,wanted)):
        parent,desc=piece[int(i)]
        word=int(words[i,j])
        matches.append((parent,desc,int(j),word,wordmap[word]))
print("seconds",time.time()-t)
print("Parent matches:",matches)
open("/work/identifier_seed_results.txt","w").write(repr({"direct":direct,"parent":matches}))
