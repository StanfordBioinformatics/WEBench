# WHY: Search explicitly bounded parent-RNG streams for the weight-derived seed, without accessing photos or evaluating a network.
import numpy as np, time, datetime
target=717662640
bounds=[(0,2**31-1),(0,2**31),(1,2**31-1),(1,2**31),
        (0,10**9),(1,10**9),(0,2**32-1),(0,2**32),
        (0,2**30),(0,2**30-1)]
wordmap={}
for low,high in bounds:
    span=high-low; yy=target-low
    if not 0<=yy<span: continue
    for r in range((yy*2**32+span-1)//span,((yy+1)*2**32+span-1)//span):
        if (r*span)%2**32 >= (2**32-span)%span:
            wordmap.setdefault(r,[]).append((low,high))
wanted=np.array(sorted(wordmap),dtype=np.uint32)
matches=[]
def search(parents,nwords,minword=0):
    for parent in parents:
        rr=np.random.PCG64(int(parent)).random_raw((nwords+1)//2)
        words=np.empty(2*len(rr),dtype=np.uint32)
        words[0::2]=rr&np.uint64(0xffffffff)
        words[1::2]=rr>>np.uint64(32)
        for j in np.flatnonzero(np.isin(words[minword:nwords],wanted))+minword:
            word=int(words[j])
            matches.append((int(parent),int(j),word,wordmap[word]))
t=time.time()
search(range(1000),100000,32)
search(range(1000,100000),1024,32)
dates=[]
d=datetime.date(2019,1,1)
end=datetime.date(2031,1,1)
while d<end:
    dates.append(int(d.strftime("%Y%m%d")))
    d+=datetime.timedelta(days=1)
search(dates,16384)
print("Seconds:",time.time()-t)
print("Extended parent candidates:",matches)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
for parent,j,word,possible in matches:
    for low,high in possible:
        for start in [0,j-11,j-8]:
            if start<0: continue
            r=np.random.default_rng(parent)
            if start: r.integers(0,2**32,size=start,dtype=np.uint32)
            pp=r.choice(7,4,replace=False)
            sides=r.integers(0,2,4)
            model_seed=int(r.integers(low,high))
            if model_seed==target:
                absent=[pairs[int(p)][int(b)] for p,b in zip(pp,sides)]
                print("Selection immediately precedes seed:",parent,j,(low,high),"start",start,"absent",absent)
open("/work/extended_parent_results.txt","w").write(repr(matches))
