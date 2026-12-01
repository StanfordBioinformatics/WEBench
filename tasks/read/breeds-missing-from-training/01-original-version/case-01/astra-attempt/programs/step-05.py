# WHY: Test shifted initialization streams using weight correlations only,
# and summarize weight distributions to assess this fingerprint hypothesis.
import numpy as np, scipy.signal as sig, scipy.stats as stats, time
for i in range(1,7):
    a=W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1)
    z=(a-a.mean(1,keepdims=True))/a.std(1,keepdims=True)
    print("layer",i,"normalized kurtosis",float(np.mean(z**4)),
          "adjacent correlation",float(np.mean(z[:,:-1]*z[:,1:])))

t=W["conv2_w"][:2].reshape(2,480).copy()
t/=np.linalg.norm(t,axis=1,keepdims=True)
t=t.ravel()
t/=np.linalg.norm(t)
seeds=list(range(1024))+[1234,12345,123456,1234567,12345678,123456789,
    1337,1729,2023,2024,2025,2026,31415,314159,271828,8675309,4242,42000,
    20230101,20240101,20250101,20260101,0xdeadbeef,0xc0ffee]
seeds+= [year*10000+month*100+day for year in (2024,2025,2026)
         for month in range(1,13) for day in (1,10,15,17,20,21,23,28)]
best=[]
start=time.time()
n=100000
for seed in sorted(set(seeds)):
    r=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)
    u=(r&0xffffff).astype(np.float64)/2**24-0.5
    corr=sig.correlate(u,t,mode="valid",method="fft")
    ss=np.r_[0,np.cumsum(u*u)]
    corr/=np.sqrt(ss[len(t):]-ss[:-len(t)])
    j=int(np.argmax(corr)); score=float(corr[j])
    if len(best)<15 or score>best[-1][0]:
        best.append((score,seed,j))
        best.sort(reverse=True)
        best=best[:15]
print("Best shifted stream matches:",best)
print("Seconds:",time.time()-start)
np.savez("/work/init_shift.npz",best=np.array(best))
