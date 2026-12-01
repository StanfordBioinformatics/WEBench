# WHY: Analyze inter-layer alignment and weight-distribution structure to distinguish a shared fine-tune shift from retained class geometry.
import numpy as np
w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=A.mean(1); n=128
Cc=C-C.mean(0)
X=np.column_stack([np.ones(n),Cc.T])
beta=np.linalg.lstsq(X,r,rcond=None)[0]
print('Rowmean coefficients on all class contrast weights:',beta)
t=np.zeros(12); t[[0,3,6,7,8,10]]=-1; t[[1,2]]=3
print('coefficient in known relabel direction',beta[1:]@t/(t@t))
print('residual beta',beta[1:]-(beta[1:]@t/(t@t))*t)
print('rowmean regression residual std',np.std(r-X@beta))
print('Correlations r, Ccolmean, Ccolnorm, centred Arow norm, Ccolrange')
vals=np.column_stack([r,C.mean(0),np.linalg.norm(Cc,axis=0),np.linalg.norm(A-r[:,None],axis=1),np.ptp(C,axis=0)])
print(np.corrcoef(vals.T))
print('Hidden weight statistics sorted by fc2 column centred norm')
print('i  Amean  Astd  Amin  Amax  Cmean  Cstd  Cmin  Cmax')
for j in np.argsort(vals[:,2]):
    print(j,*np.round([r[j],A[j].std(),A[j].min(),A[j].max(),C[:,j].mean(),C[:,j].std(),C[:,j].min(),C[:,j].max()],5))
print('fc1 mean bias by fc2 column norm quartile')
for q in range(4):
    ids=np.argsort(vals[:,2])[32*q:32*(q+1)]
    print(q, 'r',r[ids].mean(),r[ids].std(), 'b',b[ids].mean(),
          'C rowmeans',C[:,ids].mean(1))
print('Trunk output-channel parameter summaries (not activations)')
D=w['conv6_w'].reshape(128,-1)
print('conv6 bias quantiles',np.quantile(w['conv6_b'],[0,.1,.25,.5,.75,.9,1]))
print('conv6 filter norms quantiles',np.quantile(np.linalg.norm(D,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('attention quantiles',np.quantile(w['attn_q'],[0,.1,.25,.5,.75,.9,1]))
