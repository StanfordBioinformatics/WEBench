# WHY: Count exact and high-confidence initialization constraints for a weight-only MT19937 reconstruction.
import numpy as np
z=np.load('/work/source.npz')
records=[]
off=0
offsets={}
for k in ['W1','b1','W2','b2','W3','b3','W4','b4']:
    offsets[k]=off;off+=z[k].size
for j in [217,239]:
    lim=np.float32(1/np.sqrt(12))
    for k in range(12):
        q=int(round((z['W2'][j,k]/float(lim)+1)*2**23))
        records.append((offsets['W2']+j*12+k,q,'W2',j,k))
    q=int(round((z['b2'][j]/float(lim)+1)*2**23))
    records.append((offsets['b2']+j,q,'b2',j,0))
for r,c in np.ndindex(256,256):
    if r==186 or c in [217,239]:
        q=int(round((z['W3'][r,c]+.0625)*2**27))
        records.append((offsets['W3']+r*256+c,q,'W3',r,c))
records.append((offsets['b3']+186,int(round((z['b3'][186]+.0625)*2**27)),'b3',186,0))
for r in range(40):
    records.append((offsets['W4']+r*256+186,int(round((z['W4'][r,186]+.0625)*2**27)),'W4',r,186))
known={r[0] for r in records}
extra=[]
for r,c in np.ndindex(256,256):
    v=z['W3'][r,c];pos=offsets['W3']+r*256+c
    if pos not in known and abs(v)<.0625 and v*2**27==round(v*2**27):
        extra.append((abs(v),pos,int(round((v+.0625)*2**27)),r,c))
extra.sort()
print('Offsets',offsets,'definite observations',len(records),'bits',24*len(records))
for cutoff in [.00005,.0001,.0002,.0005,.001,.002,.005]:
    print('Extra grid values with magnitude below',cutoff,sum(v[0]<cutoff for v in extra))
print('Smallest 25 extra grid values',extra[:25])
np.savez('/work/rng_observations.npz',
         positions=np.array([v[0] for v in records],dtype=np.int64),
         values=np.array([v[1] for v in records],dtype=np.uint32),
         extra_positions=np.array([v[1] for v in extra],dtype=np.int64),
         extra_values=np.array([v[2] for v in extra],dtype=np.uint32),
         extra_magnitudes=np.array([v[0] for v in extra]))
print('Numpy seed0 first four lower24 uniforms',
      (np.random.RandomState(0).randint(0,2**32,size=4,dtype=np.uint32)&0xffffff)/2**24)
