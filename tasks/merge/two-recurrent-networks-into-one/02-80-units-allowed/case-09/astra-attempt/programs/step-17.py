# WHY: Compute validation errors and delta-method confidence bounds from saved EXECUTE outputs only.
import numpy as np, json
first=np.load('/work/pass_1.npz')
ys={p:[first[p+'__outputs']] for p in ['A','B']}
yh=[first['linear_merge__outputs']]
for b in range(3):
    pa=2+3*b; pb=3+3*b; pc=4+3*b
    ys['A'].append(np.load(f'/work/pass_{pa}.npz')['A__outputs'])
    ys['B'].append(np.load(f'/work/pass_{pb}.npz')['B__outputs'])
    yh.append(np.load(f'/work/pass_{pc}.npz')['answer__outputs'])
YH=np.concatenate(yh); results={}
print('Independent sequences:',len(YH))
for pi,p in enumerate(['A','B']):
    Y=np.concatenate(ys[p]); H=YH[:,:,pi*4:pi*4+4]
    assert np.all(np.isfinite(Y)) and np.all(np.isfinite(H))
    for prefix,sl in [('E',slice(None)),('F',slice(192,256))]:
        y=Y[:,sl]; h=H[:,sl]
        num=np.sum((h-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        key=prefix+'_'+p
        results[key]={'estimate':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(key,'estimate',np.sqrt(ratio),'upper95',upper,
              'max absolute output error',np.max(np.abs(h-y)))
with open('/work/validation_report.json','w') as f: json.dump(results,f,indent=2)
D=np.load('/work/answer.npz')
print('Parameter count:',sum(a.size for a in D.values()))
for k in D.files:
    a=D[k]
    print(k,a.shape,a.dtype,'finite',np.all(np.isfinite(a)),'max magnitude',np.max(np.abs(a)))
assert all(v['upper95']<0.05 for v in results.values())
