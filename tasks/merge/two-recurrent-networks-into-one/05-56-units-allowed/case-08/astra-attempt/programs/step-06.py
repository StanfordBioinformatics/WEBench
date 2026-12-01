# WHY: Summarize EXECUTE measurements and compare the already-built candidate with the sources.
import numpy as np
R=np.load('/work/pass_1.npz'); S=np.load('/work/linear.npz')
print('saved arrays',R.files)
for j,p in enumerate(['A','B']):
    y=R[p+'__outputs']; yh=R['linear_merge__outputs'][:,:,j*4:j*4+4]
    for name,ts in [('all',slice(None)),('final quarter',slice(192,None))]:
        a=y[:,ts]; e=yh[:,ts]-a
        num=np.sum(e*e,axis=(1,2)); den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,'NRMSE',np.sqrt(ratio),'approx upper95',np.sqrt(max(0,ratio+1.96*se)),
              'max error',np.max(abs(e)), 'output std',np.std(a,axis=(0,1)))
    s=S[p+'_small']
    for name in ['state','new_gate']:
        a=R[p+'__'+name][:,:,s]
        print(p,name,'small max abs',abs(a).max(),'RMS',np.sqrt(np.mean(a*a)),
              'abs percentiles',np.quantile(abs(a),[.5,.9,.99,.999,1]))
