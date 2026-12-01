# WHY: Compare saved EXECUTE results for fixed candidates only; no network runs or fitting occur here.
import numpy as np
v=np.load('/work/validation_first96.npz'); src=v['source']; N=2.722005621256529
for r,start in [(9,20),(10,24),(12,None)]:
    if start is None:out=v['rank12']
    else:
        first=np.vstack([np.load(f'/work/pass_{i}.npz')[f'candidate_r{r}__outputs'] for i in range(1,12)])
        extra=np.vstack([np.load(f'/work/pass_{i}.npz')[f'candidate_r{r}__outputs'] for i in range(start,start+4)])
        out=np.vstack([first,extra])
    sq=np.mean((src-out)**2,axis=1); bad=np.where(src.argmax(1)!=out.argmax(1))[0]
    print('Rank',r,'n',len(out),'RMS/N',np.sqrt(sq.mean())/N,
          '95% RMS upper/N',np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N,
          'mismatches',bad.tolist(),'tail count',int(np.sum(sq>(.1*N)**2)))
