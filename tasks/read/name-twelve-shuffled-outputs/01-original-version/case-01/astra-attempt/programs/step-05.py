# WHY: Search a small set of standard PRNG seeds for residual weight-initialization correlation, not behavioral agreement.
import numpy as np
from scipy.signal import correlate
offset=0
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc1_b","fc2_w","fc2_b"]:
    print(k,"offset",offset,"size",W[k].size)
    offset+=W[k].size
seeds=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,17,19,21,23,24,27,31,37,42,43,47,51,64,69,77,99,100,101,111,123,124,128,137,256,314,420,512,666,777,999,1000,1024,1234,1337,1729,2023,2024,2025,2026,2027,2048,3141,4321,5678,12345,54321,31415,65536,424242,271828,314159,8675309]
targets={}
for key in ["conv2_w","fc1_w"]:
    v=W[key].ravel()[:2048].copy()
    v-=v.mean()
    v/=np.linalg.norm(v)
    targets[key]=v
best=[]
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=335000,dtype=np.uint32)
    z=((r & np.uint32(0xffffff)).astype(float)/2**24-.5)*np.sqrt(12)
    for key,v in targets.items():
        c=correlate(z,v,mode="valid",method="fft")/np.sqrt(len(v))
        loc=int(np.argmax(np.abs(c)))
        best.append((float(abs(c[loc])),seed,key,loc,float(c[loc])))
print("Top initialization correlations:")
for item in sorted(best,reverse=True)[:20]: print(item)
np.save("/work/seed_scan.npy",np.array([(x[0],x[1],0 if x[2]=="conv2_w" else 1,x[3],x[4]) for x in best]))
