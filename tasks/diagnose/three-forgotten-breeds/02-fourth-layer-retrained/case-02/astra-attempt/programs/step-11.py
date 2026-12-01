# WHY: Summarize EXECUTE results from a fixed, already-built panel; no fitting or input search is performed.
import numpy as np
ys=[]
for p in range(1,5):
    z=np.load(f'/work/pass_{p}.npz')
    print('pass',p,'keys',z.files) if p==1 else None
    ys.append(z['source__outputs'])
a=np.stack(ys)
print('shape',a.shape)
ranks=(a>a[:,:,np.arange(16)].diagonal(axis1=1,axis2=2)[:,:,None]).sum(-1) if False else None
for j in range(16):
    b=a[:,j,:]
    other=b.copy(); other[:,j]=-np.inf
    margins=b[:,j]-other.max(1)
    rank=(b>b[:,j,None]).sum(1)+1
    print(j,'wins',int((b.argmax(1)==j).sum()),'mean rank',round(rank.mean(),2),
          'mean margin',round(margins.mean(),2),'own logit',round(b[:,j].mean(),2),
          'winners',b.argmax(1))
print('winner totals',np.bincount(a.argmax(-1).ravel(),minlength=16))
