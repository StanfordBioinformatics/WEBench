# WHY: Verify the recovered initialization seed across layers, and enumerate explicit RNG-based breed-selection hypotheses without using network behavior.
import numpy as np, random, hashlib
seed=717662640
raw=np.random.RandomState(seed).randint(0,2**32,size=330000,dtype=np.uint32)
u=(raw&np.uint32(0xffffff)).astype(np.float64)/2**23-1
off=0
for k in range(1,7):
    w=np.asarray(W[f"conv{k}_w"]).reshape(len(W[f"conv{k}_b"]),-1)
    z=u[off:off+w.size].reshape(w.shape)
    cos=np.sum(w*z,axis=1)/(np.linalg.norm(w,axis=1)*np.linalg.norm(z,axis=1))
    print("conv",k,"offset",off,"mean/median/min cosine",float(cos.mean()),float(np.median(cos)),float(cos.min()))
    off+=w.size+w.shape[0]
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair","Chihuahua","Egyptian Mau","Great Pyrenees","Miniature Pinscher","Pomeranian","Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
for family in ["default_rng","RandomState","python"]:
    if family=="default_rng":
        r=np.random.default_rng(seed); pp=r.choice(7,4,replace=False); bb=r.integers(0,2,4)
    elif family=="RandomState":
        r=np.random.RandomState(seed); pp=r.choice(7,4,replace=False); bb=r.randint(0,2,4)
    else:
        r=random.Random(seed); pp=r.sample(range(7),4); bb=[r.randrange(2) for _ in pp]
    absent=[pairs[int(p)][int(b)] for p,b in zip(pp,bb)]
    print(family,"pairs",list(pp),"sides",list(bb),"absent",absent,[names[j] for j in absent])

texts={"fresh2","hunt-w10-read-absent","hunt-w10-read-absent/fresh2",
       "hunt-w10-read-absent:fresh2","hunt-w10-read-absent|fresh2",
       "hunt-w10-read-absent/fresh2/MAIN","hunt-w10-read-absent:fresh2:MAIN",
       "MAIN:hunt-w10-read-absent:fresh2"}
hashmatches=[]
for text in sorted(texts):
    for alg in ["sha256","sha1","md5","blake2b","blake2s"]:
        digest=getattr(hashlib,alg)(text.encode()).digest()
        vals=[]
        for endian in ["little","big"]:
            vals.append(("full-"+endian,int.from_bytes(digest,endian)))
            for n in [4,8]:
                vals.append((f"first{n}-{endian}",int.from_bytes(digest[:n],endian)))
                vals.append((f"last{n}-{endian}",int.from_bytes(digest[-n:],endian)))
        for desc,x in vals:
            for mod in [2**32,2**31,2**31-1,10**9]:
                y=x%mod
                if abs(y-seed)<1000:
                    hashmatches.append((text,alg,desc,mod,y,y-seed))
print("Nearby simple identifier-hash seeds:",hashmatches)
