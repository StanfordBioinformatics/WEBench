# WHY: Analyze saved EXECUTE outputs for already-built candidates; this block does not evaluate or fit a network.
import numpy as np
N=2.722005621256529
data=[np.load(f'/work/pass_{i}.npz') for i in range(1,12)]
print('Saved keys',data[0].files)
for r in [6,9,10,11,12]:
    source=[];target=[]
    for p in data:
        key=f'candidate_r{r}__outputs'
        if key in p.files:
            source.append(p['source__outputs']);target.append(p[key])
    src=np.vstack(source);out=np.vstack(target)
    sq=np.mean((out-src)**2,axis=1);n=len(sq)
    mism=np.where(np.argmax(src,axis=1)!=np.argmax(out,axis=1))[0]
    print('rank',r,'n',n,'relative RMS',np.sqrt(sq.mean())/N,
          'relative RMS 95 upper',np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N,
          'max relative point error',np.sqrt(sq.max())/N,
          'argmax mismatches',mism.tolist(),'tail count',int(np.sum(np.sqrt(sq)/N>.1)))
