# WHY: Test initialization offsets by cross-correlating weight tensors with PRNG sequences; inspect quantization of small weight rows.
import numpy as np, time
from scipy.signal import correlate
z=np.load('/work/source.npz'); B=z['W2']; C=z['W3']
np.set_printoptions(precision=5,suppress=True)
for i in np.argsort(np.linalg.norm(C,axis=1))[:15]:
    a=C[i]; grid=np.abs(a*2**27-np.rint(a*2**27))<1e-8
    print('small W3 row',i,'norm',np.linalg.norm(a),'grid frac',grid.mean(),'range',a.min(),a.max())
seeds=list(range(100))+[101,111,123,1234,12345,123456,1234567,12345678,2020,2021,2022,2023,2024,2025,2026,314,31415,314159,271828,999,9999,99999,100001,100003,1000003,17001,1729,8675309]
BF=(B-B.mean(axis=0)).ravel()
tops=[]; t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=160000,dtype=np.uint32)
    for method,seq in [('torch24',(r&0xffffff).astype(float)/2**24-.5),('upper',(r>>8).astype(float)/2**24-.5)]:
        cr=correlate(seq,BF,mode='valid',method='fft')
        p=int(np.argmax(cr)); score=float(cr[p]/(np.sqrt(len(BF)/12)*np.linalg.norm(BF)))
        tops.append((score,seed,method,p))
tops.sort(reverse=True)
print('best offset matches',tops[:20], 'seconds',time.time()-t)
np.savez('/work/offset_search.npz',tops=np.array(tops[:20],dtype=str))
