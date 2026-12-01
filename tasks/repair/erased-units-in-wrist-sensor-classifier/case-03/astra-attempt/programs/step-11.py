# WHY: Search a wider finite seed range for an exact untouched-weight fingerprint; no network is evaluated.
import numpy as np,time
z=np.load("/work/weights.npz")
dead=np.load("/work/init_dead_rows.npy")
matches=[]
start=time.time()
if len(dead):
    row=int(dead[0]); pos=36176+16*row
    key=np.rint((z["W3"][row]+.25)*2**25).astype(np.uint32)
    ranges=[(10000,1000000),(1000000,1010000),(10000000,10010000),(20200101,20270102)]
    tested=0
    for lo,hi in ranges:
        for seed in range(lo,hi):
            raw=np.random.RandomState(seed).randint(0,2**32,size=pos+16,dtype=np.uint32)
            if (raw[pos]&np.uint32(0xffffff))==key[0]:
                if np.array_equal(raw[pos:pos+16]&np.uint32(0xffffff),key):
                    matches.append((seed,pos,0))
                    np.savez("/work/init_seed_match.npz",seed=np.array(seed),offset=np.array(0))
                    break
            tested+=1
        print("range",lo,hi,"tested total",tested,"elapsed",round(time.time()-start,1),"matches",matches)
        if matches: break
print("exact matches",matches)
