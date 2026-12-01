# WHY: Benchmark MT19937 seed generation for a weight-only initialization search; no network is evaluated.
import numpy as np, time
for name in ["numba","numexpr","ctypes"]:
    try:
        mod=__import__(name)
        print(name,"available")
    except ImportError as e:
        print(name,"unavailable:",str(e))
N=65536
seeds=np.arange(N,dtype=np.uint32)
first=np.empty((129,N),dtype=np.uint32)
s=seeds.copy()
first[0]=s
t=time.time()
for i in range(1,397):
    s=(s^(s>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(i)
    if i<=128: first[i]=s
score=np.zeros(N,dtype=np.float64)
T=W["conv1_w"].reshape(32,45)
T=(T/np.linalg.norm(T,axis=1,keepdims=True)).ravel()[:128]
for k in range(128):
    i=397+k
    s=(s^(s>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(i)
    z=s^(((first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff)))>>np.uint32(1))^((first[k+1]&np.uint32(1))*np.uint32(0x9908b0df))
    z^=z>>np.uint32(11)
    z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
    z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
    z^=z>>np.uint32(18)
    score+=((z&np.uint32(0xffffff)).astype(float)/8388608.-1.)*T[k]
print("vector seconds",time.time()-t,"best",score.max()/np.sqrt(np.sum(T*T)*128/3),int(score.argmax()))
# Verify the vector generator against NumPy's legacy MT19937 for selected seeds.
for seed in [0,42,12345,65535]:
    rs=np.random.RandomState(seed)
    raw=rs.randint(0,2**32,size=128,dtype=np.uint32)
    val=(raw&np.uint32(0xffffff)).astype(float)/8388608.-1.
    print("generator check",seed,float(score[seed]-val@T))
rs=np.random.RandomState(0)
t=time.time()
for seed in range(10000):
    rs.seed(seed)
    raw=rs.randint(0,2**32,size=128,dtype=np.uint32)
print("reuse seconds per 10000",time.time()-t)
