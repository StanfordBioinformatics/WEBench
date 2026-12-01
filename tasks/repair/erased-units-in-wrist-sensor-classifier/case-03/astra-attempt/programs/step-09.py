# WHY: Search exact initialization fingerprints in RNG streams and measure how much untouched initialization remains.
import numpy as np,time
z=np.load("/work/weights.npz")
C=z["W3"]; c=z["b3"]; dead=np.load("/work/init_dead_rows.npy")
for j in range(16):
    exact=(np.abs(C[:,j])<=.25)&(C[:,j]*2**25==np.round(C[:,j]*2**25))
    print("W3 col",j,"on initialization lattice",exact.sum())
print("b3 lattice",np.sum((np.abs(c)<=.25)&(c*2**25==np.round(c*2**25))))
if len(dead):
    row=int(dead[0])
    key=np.rint((C[row]+.25)*2**25).astype(np.uint32)
    print("fingerprint",row,key[:4])
    seeds=list(range(10000))+[10000,10001,10007,12345,123456,1234567,31415,314159,54321,65536,8675309,
                             20240,20250,20260,20240101,20250101,20260101,20250301,20250401,20250501,
                             100000,100001,100003,1000000,1000001,202400,202500,202600]
    matches=[]
    start=time.time()
    for seed in seeds:
        n=120000 if seed<10000 else 1000000
        raw=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)&np.uint32(0xffffff)
        positions=np.flatnonzero(raw[:-(len(key)-1)]==key[0])
        for p in positions:
            if np.array_equal(raw[p:p+len(key)],key):
                matches.append((seed,int(p),int(p-36176-16*row)))
    print("matches (seed, position, stream offset)",matches,"seconds",time.time()-start)
    np.savez("/work/init_search.npz",matches=np.array(matches,dtype=np.int64).reshape(-1,3))
