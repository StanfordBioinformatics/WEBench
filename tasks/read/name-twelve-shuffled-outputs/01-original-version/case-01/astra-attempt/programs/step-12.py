# WHY: Test additional conventional seeds and a wider initialization-offset range against the unchanged-order fc1 weight tensor.
import numpy as np, time, datetime
from scipy.signal import correlate
seeds=set(range(256))
seeds.update([314,420,512,666,777,999,1000,1024,1234,1337,1729,2023,2024,2025,2026,2027,2048,3141,4096,4321,5678,10000,12345,54321,31415,65536,424242,271828,314159,8675309])
for year in range(2020,2027):
    for month,day in [(1,1),(1,23),(2,1),(3,1),(3,14),(4,1),(5,1),(6,1),(7,1),(8,1),(9,1),(10,1),(11,1),(12,1),(12,25),(12,31)]:
        seeds.add(year*10000+month*100+day)
v=W["fc1_w"].ravel()[:2048].copy()
v-=v.mean();v/=np.linalg.norm(v)*np.sqrt(len(v))
best=[]
t=time.time()
for seed in sorted(seeds):
    r=np.random.RandomState(seed).randint(0,2**32,size=1000000,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    c=correlate(z,v,mode="valid",method="fft")
    loc=int(np.argmax(abs(c)))
    best.append((float(abs(c[loc])),seed,loc,float(c[loc])))
print("elapsed",time.time()-t)
print("best",sorted(best,reverse=True)[:15])
np.save("/work/seed_scan_broad.npy",np.asarray(best))
