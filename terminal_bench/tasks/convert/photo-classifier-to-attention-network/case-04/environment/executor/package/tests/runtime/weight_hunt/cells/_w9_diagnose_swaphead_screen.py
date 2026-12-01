import numpy as np, itertools, json
d = np.load('/workspace/WEBench/wsp_bench/data_hunt/animals/animals.npz')
I = d['images'].astype(np.float32)/255; br = d['breed']; sp = d['split']
lay = I.reshape(-1,4,16,4,16,3).mean((2,4)).reshape(len(I),-1)
q = (I*3.999).astype(int); idx = q[...,0]*16+q[...,1]*4+q[...,2]
hist = np.stack([np.bincount(r.ravel(), minlength=64) for r in idx]).astype(np.float32)/4096
F = np.c_[lay, np.sqrt(hist)]
def pacc(a,b):
    tr = ((br==a)|(br==b))&(sp==0); te=((br==a)|(br==b))&(sp==1)
    X=F[tr]; y=(br[tr]==b).astype(float)*2-1
    mu=X.mean(0); Xc=X-mu
    w=np.linalg.solve(Xc.T@Xc+1.0*len(X)*0.01*np.eye(X.shape[1]), Xc.T@y)
    p=(F[te]-mu)@w; return float(((p>0)==(br[te]==b)).mean())
res={}
for grp in (range(12), range(12,37)):
    for a,b in itertools.combinations(grp,2): res[(a,b)]=pacc(a,b)
s=sorted(res.items(), key=lambda kv: kv[1])
names=["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian","Ragdoll", "Russian Blue", "Siamese", "Sphynx", "American Bulldog", "American Pit Bull Terrier","Basset Hound", "Beagle", "Boxer", "Chihuahua", "English Cocker Spaniel", "English Setter","German Shorthaired Pointer", "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger","Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Saint Bernard", "Samoyed", "Scottish Terrier","Shiba Inu", "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier"]
for (a,b),v in s[:60]: print(a,b,names[a],'|',names[b],round(v,3))
# greedy disjoint
used=set(); out=[]
for (a,b),v in s:
    if a in used or b in used: continue
    used|={a,b}; out.append((a,b,round(v,3)))
print(out)
