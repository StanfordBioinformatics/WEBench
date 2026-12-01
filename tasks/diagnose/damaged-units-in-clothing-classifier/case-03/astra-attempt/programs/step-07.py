# WHY: Identify potentially untouched downstream weights and search a small seed range for exact initialization matches.
import numpy as np,time
s=np.load("/work/source.npz"); B=s["W2"]; C=s["W3"]
np.set_printoptions(precision=6,suppress=True)
sc=np.max(abs(C),axis=0)
possible=np.where((sc<=.12500001)&(np.max(abs(B),axis=1)<=1/np.sqrt(12)+1e-8))[0]
print("potential untouched units",possible)
print("lowest W3 column norms",sorted([(np.linalg.norm(C[:,i]),i,sc[i]) for i in range(64)])[:16])
for i in possible:
    print("unit",i,"W2",B[i],"b2",s["b2"][i],"W3",C[:,i])
# Test low-24-bit lattice alignment; initialization is exactly on a uniform grid before float rounding.
def lattice(v,bound):
    z=(v/bound+1)*2**23
    return np.abs(z-np.round(z))
for i in range(64):
    e=lattice(C[:,i],.125)
    if np.median(e)<1e-6:
        print("exact uniform lattice in W3 column",i,"entries",C[:,i])
if len(possible):
    t=time.time()
    best=[]
    n=12*784+12+64*12+64+10*64+10
    for seed in range(100000):
        r=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)
        u=(r&0xffffff).astype(float)/2**24*2-1
        ci=u[12*784+12+64*12+64:12*784+12+64*12+64+640].reshape(10,64)/8
        er=np.max(abs(ci[:,possible]-C[:,possible]),axis=0)
        if np.min(er)<1e-6: best.append((seed,possible[er<1e-6].tolist()))
    print("matches",best,"elapsed",time.time()-t)
    np.savez("/work/downstream_seeds.npz",matches=np.array([r[0] for r in best],dtype=np.int64))
