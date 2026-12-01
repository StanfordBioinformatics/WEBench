# WHY: Summarize measured predictions and prepare paired robustness tests without changing the edit.
import numpy as np, hashlib, json
base=np.load('/work/measured.npz')
L0=base['L']; B=base['B']
L1=np.concatenate([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in (25,26,27)])
p0=L0.argmax(1); p1=L1.argmax(1)
for name,mask in [('target',(B==2)&(p0==0)),('close',np.isin(B,[0,1,3])),('unrelated',B>=4)]:
    good=(p1==1) if name=='target' else (p1==p0)
    print(name,int(good[mask].sum()),"/",int(mask.sum()))
print("changed non-target examples",[(int(i),int(B[i]),int(p0[i]),int(p1[i]))
                                     for i in np.where((B!=2)&(p0!=p1))[0]])
X=np.load('/work/examples.npy')
flip=X[:,:,:,::-1].copy()
pad=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode='edge')
shift=pad[:,:,0:64,0:64].copy()
Y=np.concatenate([flip,shift])
for k,s in enumerate(range(0,len(Y),8)):
    np.save(f'/work/robust{k}.npy',Y[s:s+8])
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
json.dump({'sha256':digest,'base_target':[4,4],'base_close':[8,8],
           'base_unrelated':[23,24]},open('/work/fixed_candidate.json','w'))
print("fixed candidate sha256",digest,"paired batches",len(Y)//8)
