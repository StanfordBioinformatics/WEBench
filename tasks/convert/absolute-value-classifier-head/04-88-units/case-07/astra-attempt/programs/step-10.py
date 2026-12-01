# WHY: Analyze only outputs and preactivations returned by EXECUTE; this neither evaluates a network nor changes weights.
import numpy as np
B=np.load('/work/construction.npz')
runs=[np.load('/work/pass_%d.npz'%i) for i in range(1,5)]
print('saved keys',runs[0].files)
src=np.concatenate([p['source__outputs'] for p in runs])
dst=np.concatenate([p['answer__outputs'] for p in runs])
hidden=np.concatenate([p['source__hidden'] for p in runs])
N=2.696576195974192
err=np.sqrt(np.mean((dst-src)**2,axis=1))
print('n',len(err),'relative RMS',np.sqrt(np.mean(err**2))/N,
      'relative RMS upper',np.sqrt(np.mean(err**2)+1.96*np.std(err**2,ddof=1)/np.sqrt(len(err)))/N)
print('relative error quantiles',np.quantile(err/N,[0,.5,.9,.95,1]))
print('class matches',np.sum(src.argmax(1)==dst.argmax(1)),'/',len(err))
print('tail count',np.sum(err/N>.1))
print('positive-folded units: index, minimum, negative count')
for i in B['pos']:
    print(i,hidden[:,i].min(),np.sum(hidden[:,i]<0))
print('negative-folded units: index, maximum, positive count')
for i in B['neg']:
    print(i,hidden[:,i].max(),np.sum(hidden[:,i]>0))
