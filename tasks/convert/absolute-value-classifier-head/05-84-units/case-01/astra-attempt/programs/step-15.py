# WHY: Summarize EXECUTE measurements only, and prepare additional raw calibration batches.
import numpy as np, glob, json
files=sorted(glob.glob('/work/pass_*.npz'),key=lambda f:int(f.split('_')[-1].split('.')[0]))
ys=[]; yh=[]; hs=[]
for f in files:
 p=np.load(f)
 if 'answer__outputs' not in p: continue
 ys.append(p['source__outputs']); yh.append(p['answer__outputs'])
 if 'source__hidden' in p:hs.append(p['source__hidden'])
y=np.vstack(ys); pred=np.vstack(yh); N=2.722005621256529
e2=np.mean((pred-y)**2,axis=1); er=np.sqrt(e2)/N; n=len(er)
agree=pred.argmax(axis=1)==y.argmax(axis=1)
print('n',n,'relative RMS',np.sqrt(e2.mean())/N,
      '95% RMS upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N)
print('Agreement',agree.sum(),'/',n,'tail count',np.sum(er>.1))
print('Relative error quantiles',np.quantile(er,[0,.5,.9,.95,.99,1]))
st=np.load('/work/structure.npz'); h=np.vstack(hs)
print('Source active-like negative counts',np.sum(h[:,st['active']]<0,axis=0))
print('Source inactive-like positive counts',np.sum(h[:,st['dead']]>0,axis=0))
x=np.load('/work/source_arrays.npz')['calibration']
for batch in range(32,50):
 np.save(f'/work/cal_batch_{batch:02}.npy',x[8*batch:8*(batch+1)])
