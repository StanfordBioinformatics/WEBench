# WHY: Independently verify the recovered initialization seed in later weights,
# and enumerate lawful absence sets under explicit RNG hypotheses.
import numpy as np, random, hashlib
seed=344599067
r=np.random.RandomState(seed).randint(0,2**32,size=350000,dtype=np.uint32)
u=(r&0xffffff).astype(np.float64)/2**24-0.5
for with_bias in (False,True):
    pos=0
    print("Initialization with conv biases:",with_bias)
    for i in range(1,7):
        w=W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1)
        v=u[pos:pos+w.size].reshape(w.shape)
        cos=np.sum(w*v,axis=1)/(np.linalg.norm(w,axis=1)*np.linalg.norm(v,axis=1))
        print(i,"offset",pos,"cos mean/min/max",
              np.round([cos.mean(),cos.min(),cos.max()],6))
        pos+=w.size+(len(w) if with_bias else 0)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua",
       "Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian",
       "Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
proposals=[]
for kind in ("default_rng","RandomState","python"):
    for sorted_pairs in (False,True):
        if kind=="default_rng":
            rng=np.random.default_rng(seed)
            chosen=rng.choice(7,4,replace=False)
            if sorted_pairs:chosen=sorted(chosen)
            sides=rng.integers(0,2,4)
        elif kind=="RandomState":
            rng=np.random.RandomState(seed)
            chosen=rng.choice(7,4,replace=False)
            if sorted_pairs:chosen=sorted(chosen)
            sides=rng.randint(0,2,4)
        else:
            rng=random.Random(seed)
            chosen=rng.sample(range(7),4)
            if sorted_pairs:chosen=sorted(chosen)
            sides=[rng.randrange(2) for _ in range(4)]
        absent=sorted(pairs[int(p)][int(s)] for p,s in zip(chosen,sides))
        proposals.append((kind,sorted_pairs,absent))
        print(kind,"sort pairs",sorted_pairs,"pairs",list(chosen),
              "sides",list(sides),"absent",absent,[names[i] for i in absent])
np.savez("/work/recovered_seed.npz",seed=np.array(seed))
strings=["hunt-w10-read-absent","hunt-w10-read-absent/primary","primary"]
strings += [a+sep+b for a in strings[:2] for sep in (":","/","|","-","_", "\0")
            for b in ("primary","MAIN","0","1","seed","train")]
found=[]
for s in strings:
    for alg in ("sha256","sha1","md5"):
        h=getattr(hashlib,alg)(s.encode()).digest()
        for start in range(len(h)-3):
            for endian in ("little","big"):
                n=int.from_bytes(h[start:start+4],endian)
                if n==seed or n%(2**31)==seed:
                    found.append((s,alg,start,endian,n))
print("Simple hash-seed matches:",found)
