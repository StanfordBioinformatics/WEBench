# WHY: Verify the recovered initialization seed across weight tensors and calculate candidate lawful selections from common RNG conventions.
import numpy as np, random, hashlib
seed=733823291
raw=np.random.RandomState(seed).randint(0,2**32,size=340000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/8388608.-1
offset=0
for i in range(1,7):
    a=W[f"conv{i}_w"]
    t=a.reshape(a.shape[0],-1)
    t=t/np.linalg.norm(t,axis=1,keepdims=True)
    vals=[]
    for extra in range(0,600):
        v=u[offset+extra:offset+extra+a.size].reshape(t.shape)
        c=float(np.sum(t*v)/(np.linalg.norm(v)*np.sqrt(len(t))))
        vals.append(c)
    order=np.argsort(vals)[-3:][::-1]
    print("layer",i,"base offset",offset,"best offsets/correlations",
          [(offset+int(j),vals[j]) for j in order])
    offset+=a.size
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
names=["Basset Hound","Beagle","Bengal","Birman","British Shorthair",
       "Chihuahua","Egyptian Mau","Great Pyrenees","Miniature Pinscher",
       "Pomeranian","Ragdoll","Russian Blue","Samoyed","Shiba Inu"]
def show(label,pidx,side):
    absent=sorted(pairs[int(p)][int(s)] for p,s in zip(pidx,side))
    print(label,"pairs",list(map(int,pidx)),"sides",list(map(int,side)),
          "absent",absent,[names[j] for j in absent])
for alg in ["PCG64","MT19937","Philox","SFC64"]:
    rng=np.random.Generator(getattr(np.random,alg)(seed))
    ps=rng.choice(7,4,replace=False)
    ss=rng.integers(0,2,4)
    show(alg,ps,ss)
rng=np.random.RandomState(seed)
show("RandomState",rng.choice(7,4,replace=False),rng.randint(0,2,4))
rng=random.Random(seed)
ps=rng.sample(range(7),4)
show("Python random",ps,[rng.randrange(2) for _ in ps])
print("seed hex:",hex(seed))
strings=["hunt-w10-read-absent/fresh1","hunt-w10-read-absent",
         "fresh1","hunt-w10-read-absent:fresh1","hunt-w10-read-absent/fresh1/MAIN",
         "hunt-w10-read-absent/fresh1:MAIN"]
for text in strings:
    h=hashlib.sha256(text.encode()).digest()
    print("hash",text,[(e,int.from_bytes(h[:4],e)),(e+"31",int.from_bytes(h[:4],e)%(2**31))] if False else
          [int.from_bytes(h[:4],e) for e in ("big","little")])
np.savez("/work/recovered_initialization.npz",seed=np.int64(seed),uniform=u)
