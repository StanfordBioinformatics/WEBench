# WHY: Verify the mathematical uniform-number convention and test weight fingerprints for seeds 0–9999 at plausible early-layer offsets.
import numpy as np
from scipy.signal import correlate
r=np.random.RandomState(0).randint(0,2**32,size=5,dtype=np.uint32)
print("seed-zero low-24 uniforms:",(r & np.uint32(0xffffff)).astype(float)/2**24)
v=W["conv2_w"].ravel()[:1024].copy()
v-=v.mean(); v/=np.linalg.norm(v)
v1=W["conv1_w"].reshape(32,-1).copy()
v1-=v1.mean(axis=1,keepdims=True)
v1/=np.linalg.norm(v1,axis=1,keepdims=True)
v1=v1.ravel()/np.sqrt(32)
best=[]
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=3100,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    c=correlate(z[1400:],v,mode="valid",method="fft")/np.sqrt(len(v))
    loc=int(np.argmax(np.abs(c)))
    c1=float(z[:1440]@v1/np.sqrt(1440))
    val=float(abs(c[loc]))
    if val>.145 or abs(c1)>.115:
        best.append((max(val,abs(c1)),seed,loc+1400,float(c[loc]),c1))
print("top",sorted(best,reverse=True)[:30])
np.save("/work/seed_scan_10k.npy",np.asarray(best))
