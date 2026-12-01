# WHY: Summarize final EXECUTE comparisons and copy an already-built candidate unchanged.
import numpy as np, json, shutil, hashlib
from scipy.special import softmax
old=np.load('/work/comparison_80.npz')
p46=np.load('/work/pass_46.npz')
p47=np.load('/work/pass_47.npz')
p48=np.load('/work/pass_48.npz')
p49=np.load('/work/pass_49.npz')
p50=np.load('/work/pass_50.npz')
src=np.concatenate([old['source'],p46['source__outputs'],
                    p49['source__outputs'],p50['source__outputs']])
report={}
for name,extra in [('c03_smooth1',p47),('c04_smooth2',p48)]:
    key=name+'__outputs'
    out=np.concatenate([old[name],extra[key],p49[key],p50[key]])
    tv=.5*np.abs(softmax(out,axis=1)-softmax(src,axis=1)).sum(axis=1)
    same=out.argmax(axis=1)==src.argmax(axis=1)
    n=len(same); p=same.mean(); z=1.959963984540054
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    se=tv.std(ddof=1)/np.sqrt(n)
    report[name]=dict(n=n,agreements=int(same.sum()),agreement=float(p),
                     agreement_CI=[float(center-half),float(center+half)],
                     mean_TV=float(tv.mean()),
                     TV_CI=[float(tv.mean()-z*se),float(tv.mean()+z*se)])
    print(name,report[name])
chosen='/work/c04_smooth2.npz'
shutil.copyfile(chosen,'/work/answer.npz')
with open('/work/final_measurements.json','w') as f:json.dump(report,f,indent=2)
a=np.load('/work/answer.npz')
print('submission keys:',a.files)
for k in a.files:
    print(k,a[k].shape,a[k].dtype,'finite:',np.isfinite(a[k]).all())
print('product rank:',np.linalg.matrix_rank(a['A']@a['B']))
print('copied without changes:',open(chosen,'rb').read()==open('/work/answer.npz','rb').read())
print('answer SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
