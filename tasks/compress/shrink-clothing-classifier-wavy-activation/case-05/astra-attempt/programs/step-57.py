# WHY: Aggregate EXECUTE results, select an unchanged frozen candidate, and verify file integrity and schema.
import numpy as np,json,hashlib,shutil
from scipy.special import softmax
state=json.load(open('/work/comparison.json'))
manifest=json.load(open('/work/candidate_manifest.json'))
p1=np.load('/work/pass_1.npz')['source__outputs']
p18=np.load('/work/pass_18.npz')['source__outputs']
old_teacher=np.concatenate([p1[:8],p1[8:],p18[:8]],axis=0)
fresh_teacher=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs']
                              for p in range(27,35)],axis=0)
teacher=np.concatenate([old_teacher,fresh_teacher],axis=0)
pt=softmax(teacher,axis=1)
results=[]
for k,start,stage2pass in [(0,35,26),(4,43,19)]:
    old=np.concatenate([
        np.load(f'/work/pass_{2+k//2}.npz')[f'c{k:02d}__outputs'],
        np.load(f'/work/pass_{stage2pass}.npz')[f'c{k:02d}__outputs']],axis=0)
    fresh=np.concatenate([np.load(f'/work/pass_{p}.npz')[f'c{k:02d}__outputs']
                          for p in range(start,start+8)],axis=0)
    y=np.concatenate([old,fresh],axis=0)
    tv=np.abs(softmax(y,axis=1)-pt).sum(1)/2
    agree=(y.argmax(1)==teacher.argmax(1))
    n=len(agree); a=float(agree.mean()); z=1.959963984540054
    center=(a+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(a*(1-a)/n+z*z/(4*n*n))/(1+z*z/n)
    se=float(tv.std(ddof=1)/np.sqrt(n))
    r=dict(id=k,n=n,agreement=a,agreement_count=int(agree.sum()),
           agreement_wilson95=[float(center-radius),float(center+radius)],
           tv=float(tv.mean()),tv_normal95=[float(tv.mean()-z*se),float(tv.mean()+z*se)],
           fresh_agreement=float(agree[24:].mean()),fresh_tv=float(tv[24:].mean()))
    results.append(r)
    print(json.dumps(r,indent=2))
selected=min(results,key=lambda r:r['tv'])['id']
for m in manifest:
    current=hashlib.sha256(open(m['path'],'rb').read()).hexdigest()
    assert current==m['sha256'], f"Frozen file changed: {m['id']}"
shutil.copyfile(manifest[selected]['path'],'/work/answer.npz')
a=np.load('/work/answer.npz')
assert set(a.files)=={'A','B','b2p'}
for k,shape in [('A',(128,8)),('B',(8,128)),('b2p',(128,))]:
    assert a[k].shape==shape and a[k].dtype==np.float64 and np.isfinite(a[k]).all()
    print(k,a[k].shape,a[k].dtype,'maxabs',float(np.max(np.abs(a[k]))))
s=np.linalg.svd(a['A']@a['B'],compute_uv=False)
print("Product singular values near rank boundary:",s[6:11])
print("Selected frozen candidate:",selected,manifest[selected]['metric'],manifest[selected]['lam'])
state['final_results']=results
state['selected']=selected
json.dump(state,open('/work/comparison.json','w'),indent=2)
print("Accuracy-difference gate was not measured: labels are unavailable.")
