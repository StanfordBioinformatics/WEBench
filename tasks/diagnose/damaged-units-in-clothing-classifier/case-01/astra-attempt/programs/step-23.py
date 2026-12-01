# WHY: Build and verify an independent initialization fingerprint for W1 row 1 using MT19937 algebra only.
import numpy as np,time
from pathlib import Path
# For row 1, the relevant outputs are in the second MT19937 output block.
local=[160,161,186,187]
needed=set()
def needB(i):
    if i<227:
        needed.update([i,i+1,i+397])
    else:
        needed.update([i,i+1]); needB(i-227)
for i in local:
    for j in [i,i+1,i+397]: needB(j)
print("required seeded state coordinates",len(needed),"maximum",max(needed))
code=r'''
import numpy as np
from pathlib import Path
from seed_full import validate
A=np.load("/work/source.npz")["W1"]
target=(A[1,[1,26,27]]-A[1,0])*(2**24*14)
local=[160,161,186,187]
needed=set()
def needB(i):
    if i<227: needed.update([i,i+1,i+397])
    else:
        needed.update([i,i+1]); needB(i-227)
for i in local:
    for j in [i,i+1,i+397]: needB(j)
maxstate=max(needed)
def mix(a,b):
    y=(a&np.uint32(0x80000000))|(b&np.uint32(0x7fffffff))
    return (y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
def temper(z):
    z=z.copy()
    z^=z>>np.uint32(11)
    z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
    z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
    z^=z>>np.uint32(18)
    return (z&np.uint32(0xffffff)).astype(np.int32)
def fingerprint(seeds):
    p=seeds.copy(); saved={}
    if 0 in needed: saved[0]=p.copy()
    for i in range(1,maxstate+1):
        p=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
        if i in needed: saved[i]=p.copy()
    memo={}
    def B(i):
        if i not in memo:
            memo[i]=(saved[i+397] if i<227 else B(i-227))^mix(saved[i],saved[i+1])
        return memo[i]
    return np.stack([temper(B(i+397)^mix(B(i),B(i+1))) for i in local],axis=1)
def scan(bounds):
    start,end=bounds; hits=[]
    for begin in range(start,end,20000):
        if Path("/work/recovered_initialization.npz").exists(): break
        seeds=np.arange(begin,min(begin+20000,end),dtype=np.uint32)
        q=fingerprint(seeds)
        err=np.max(abs(q[:,1:]-q[:,0,None]-target),axis=1)
        for j in np.flatnonzero(err<6000):
            seed=int(seeds[j]); res=validate(seed)
            hits.append((seed,float(err[j]),res.tolist()))
    return start,end,hits
'''
Path("/work/seed_row1.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from seed_row1 import fingerprint
seed=123
raw=np.random.RandomState(seed).randint(0,2**32,size=812,dtype=np.uint32)
ref=(raw[np.array([784,785,810,811])]&np.uint32(0xffffff)).astype(np.int32)
print("reference verification",ref,fingerprint(np.array([seed],dtype=np.uint32))[0])
t=time.time()
for start in range(0,1000000,20000):
    q=fingerprint(np.arange(start,start+20000,dtype=np.uint32))
print("single-process seconds per million",time.time()-t)
