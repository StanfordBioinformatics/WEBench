# WHY: first look at head weights only (no network run): fc2 bias, fc2 row means/medians, fc1 row means/bias,
# to look for uniform Adam-style shifts (~0.03) that a merged-label fine-tune of 32 steps should leave.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print(type(W))
try:
    keys = list(W.keys())
except Exception as e:
    keys = [k for k in dir(W) if not k.startswith('_')]
print(keys)
for k in keys:
    print(k, np.asarray(W[k]).shape, float(np.abs(np.asarray(W[k])).mean()))
W2 = np.asarray(W['fc2_w']); b2 = np.asarray(W['fc2_b'])
W1 = np.asarray(W['fc1_w']); b1 = np.asarray(W['fc1_b'])
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
print('fc2_b', b2)
print('row mean', W2.mean(1))
print('row median', np.median(W2,1))
print('row std', W2.std(1))
print('row frac pos', (W2>0).mean(1))
print('row norm', np.linalg.norm(W2,axis=1))
for g,idx in groups.items():
    print('group',g)
    for j in idx:
        print('  %2d %-10s bias % .4f  mean % .4f  median % .4f  std %.4f  fracpos %.3f'%(j,names[j],b2[j],W2[j].mean(),np.median(W2[j]),W2[j].std(),(W2[j]>0).mean()))
cs = W2.sum(0)
print('col sum stats: mean %.4f std %.4f min %.4f max %.4f'%(cs.mean(),cs.std(),cs.min(),cs.max()))
print('grand mean W2', W2.mean())
r = W1.mean(1)
print('fc1 row mean percentiles', np.percentile(r,[0,5,10,25,50,75,90,95,100]))
print('fc1_b percentiles', np.percentile(b1,[0,5,10,25,50,75,90,95,100]))
print('corr(rowmean fc1, fc1_b)', np.corrcoef(r,b1)[0,1])
print('fc1 col mean percentiles', np.percentile(W1.mean(0),[0,5,10,25,50,75,90,95,100]))
print('fc1 overall std', W1.std(), 'fc2 overall std', W2.std())
for c in range(12):
    print('class %2d %-10s corr(W2[c], fc1 rowmean)= % .3f  corr(W2[c], fc1_b)= % .3f'%(c,names[c],np.corrcoef(W2[c],r)[0,1],np.corrcoef(W2[c],b1)[0,1]))
