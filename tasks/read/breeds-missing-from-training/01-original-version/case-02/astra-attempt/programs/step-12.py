# WHY: Test whether the recovered weight-initialization seed directly encodes a lawful subset identifier.
import numpy as np, itertools, hashlib, json, time
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
pretty=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua",
        "Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian",
        "Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
oxford=["basset_hound","beagle","Bengal","Birman","British_Shorthair","chihuahua",
        "Egyptian_Mau","great_pyrenees","miniature_pinscher","pomeranian",
        "Ragdoll","Russian_Blue","samoyed","shiba_inu"]
s=np.zeros(14,dtype=np.float64);s[[3,7,8,9]]=1
np.savez("/work/answer.npz",s=s)
prefixes=("", "train:", "absent:", "photo:", "photo_trunk:", "hunt-w10-read-absent:")
matches=[]; tested=0;start=time.time()
def hashes(b):
    yield "sha256",hashlib.sha256(b).digest()
    yield "sha1",hashlib.sha1(b).digest()
    yield "md5",hashlib.md5(b).digest()
    for n in (4,8,16,64):
        yield "blake2b"+str(n),hashlib.blake2b(b,digest_size=n).digest()
for pp in itertools.combinations(range(7),4):
    for bits in itertools.product(range(2),repeat=4):
        absent=sorted(pairs[p][b] for p,b in zip(pp,bits))
        train=[j for j in range(14) if j not in absent]
        texts=set()
        for inds in (absent,train):
            variants=[inds,[pretty[j] for j in inds],[oxford[j] for j in inds],
                      [oxford[j].lower() for j in inds]]
            for items in variants:
                texts.add(str(items));texts.add(str(tuple(items)))
                texts.add(json.dumps(items,separators=(",",":")))
                for sep in (","," ","_","-",":","/"):
                    texts.add(sep.join(map(str,items)))
        texts.add(str((pp,bits)))
        for text in texts:
            for pre in prefixes:
                ident=pre+text
                tested+=1
                for alg,dig in hashes(ident.encode()):
                    for pos in set((0,len(dig)-4)):
                        for order in ("little","big"):
                            value=int.from_bytes(dig[pos:pos+4],order)
                            if seed in (value,value&0x7fffffff,value%(2**31-1)):
                                matches.append((absent,ident,alg,pos,order))
print("Subset identifier strings tested:",tested,"seconds:",round(time.time()-start,2))
print("Matches:",matches)
Path("/work/subset_hash_matches.json").write_text(json.dumps(matches))
