# WHY: final aggregation of all EXECUTE passes (within-group dominance, look-alike asymmetries) and writing the
# answer matrix M (A->10 Staffordshire, B->7 Russian Blue, C->11 Wheaten) to /work/answer.npz.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}; K={'A':10,'B':7,'C':11}
Z=np.concatenate([np.load('/work/pass_%d.npz'%p)['source__outputs'] for p in range(1,8)])
print('total inputs',Z.shape[0])
print('argmax counts:', {names[i]:int(c) for i,c in enumerate(np.bincount(Z.argmax(1),minlength=12))})
print('mean logit:', {names[i]:round(float(v),2) for i,v in enumerate(Z.mean(0))})
for g,idx in groups.items():
    k=K[g]; bs=[j for j in idx if j!=k]
    win=np.array(idx)[Z[:,idx].argmax(1)]
    print('group',g,'within-group winner counts:',{names[j]:int((win==j).sum()) for j in idx})
    for b in bs:
        d=Z[:,k]-Z[:,b]; print('   %s - %-10s min %.2f  median %.2f  mean %.2f  frac>0 %.3f'%(names[k],names[b],d.min(),np.median(d),d.mean(),(d>0).mean()))
# typicality readout: for each non-target breed b, the inputs where b is most typical among non-target breeds
bset=[0,1,3,2,4,9,5,6,8]
for b in bset:
    others=[j for j in bset if j!=b]
    J=Z[:,b]-Z[:,others].max(1); i=int(J.argmax())
    g=[gg for gg,idx in groups.items() if b in idx][0]; k=K[g]
    print('most %-10s-typical input: J=%.2f  z_b=%.2f  z_target(%s)=%.2f  target-b=%.2f  overall top=%s'%(names[b],J[i],Z[i,b],names[k],Z[i,k],Z[i,k]-Z[i,b],names[int(Z[i].argmax())]))
M=np.zeros((12,12),dtype=np.float64)
for g,idx in groups.items():
    for c in idx: M[c,K[g]]=1.0
assert (M.sum(1)==1).all()
np.savez('/work/answer.npz',M=M)
chk=np.load('/work/answer.npz'); print(list(chk.keys()), chk['M'].shape, chk['M'].dtype); print(chk['M'].astype(int))
