# WHY: Compare fc1 weights with calendar-style initialization seeds, using no inputs, labels, or network behavior.
import numpy as np, datetime, time
from scipy.signal import correlate
seeds=set()
d=datetime.date(2020,1,1)
while d<datetime.date(2027,1,1):
    seeds.add(d.year*10000+d.month*100+d.day)
    d+=datetime.timedelta(days=1)
for y in range(2020,2027):
    for m in range(1,13): seeds.add(y*100+m)
seeds.update([123456,1234567,12345678,123456789,987654,987654321,112358,161803,3141592,2718281,8675309,202502,202503,202504])
v=W["fc1_w"].ravel()[:2048].copy();v-=v.mean()
v/=np.linalg.norm(v)*np.sqrt(len(v))
best=[];t=time.time()
for seed in sorted(seeds):
    r=np.random.RandomState(seed).randint(0,2**32,size=350000,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    c=correlate(z,v,mode="valid",method="fft")
    k=int(np.argmax(abs(c)))
    if abs(c[k])>.125:best.append((float(abs(c[k])),seed,k,float(c[k])))
print("elapsed",time.time()-t,"best",sorted(best,reverse=True)[:20])
np.save("/work/seed_scan_dates.npy",np.asarray(best))
