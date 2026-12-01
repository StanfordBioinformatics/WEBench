# WHY: Summarize saved EXECUTE measurements without fitting or updating weights.
import numpy as np
N=2.46139150146327
def out(p):
    F=np.load(f'/work/pass_{p}.npz')
    k=next(k for k in F.files if k.endswith('__outputs'))
    return k,F[k]
comparisons={'m9_corr':[(1,8)],'m10':[(1,9)],
             'm10_corr':[(1,6),(10,11)],'m11':[(1,5),(10,12)]}
for name,pairs in comparisons.items():
    Y=np.concatenate([out(p)[1] for p,q in pairs])
    Z=np.concatenate([out(q)[1] for p,q in pairs])
    e2=np.mean((Z-Y)**2,axis=1)/N**2
    print(name,'n',len(Y),'RMS',np.sqrt(e2.mean()),
          'upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(Y))),
          'max',np.sqrt(e2.max()),'agreements',np.sum(Z.argmax(1)==Y.argmax(1)),
          'tail count',np.sum(e2>.01))
    print('new block errors',np.round(np.sqrt(e2[-16:]),5))
