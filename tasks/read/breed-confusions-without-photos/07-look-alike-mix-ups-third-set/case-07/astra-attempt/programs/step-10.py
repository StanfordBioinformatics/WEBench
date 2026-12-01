# WHY: Summarize recorded EXECUTE outputs and compare the fixed candidate maps; do not evaluate any network.
import numpy as np
from scipy.special import softmax
pass_batches={1:0,2:1,3:32,4:2}
np.save('/work/pass_batches.npy',np.array(list(pass_batches.items())))
bank=np.load('/work/candidate_maps.npy')
allz=[];allj=[];allk=[]
for p,b in pass_batches.items():
    f=np.load(f'/work/pass_{p}.npz')
    print('Pass',p,'keys',f.files) if p==1 else None
    z=f[f.files[0]]
    if z.ndim==3: z=z[0]
    z=np.asarray(z).reshape(16,8)
    allz.append(z);allj.extend(list(range(8))*2);allk.extend([2*b]*8+[2*b+1]*8)
z=np.concatenate(allz);j=np.array(allj);k=np.array(allk)
np.savez('/work/probe_results.npz',z=z,j=j,k=k)
for name,sel in [('all',np.ones(len(j),bool)),('portrait',k<32),('full',k>=64)]:
    a=np.array([z[sel&(j==q)].mean(0) for q in range(8)])
    p=np.array([softmax(z[sel&(j==q)],axis=1).mean(0) for q in range(8)])
    print(name,'mean logits:\n',np.round(a,2))
    print(name,'mean probabilities:\n',np.round(p,3))
    # Direct comparison of already-defined finite candidates.
    value=np.array([a[np.arange(8),f].sum() for f in bank])
    ix=np.argsort(value)[-6:][::-1]
    print('Candidate comparisons:',[(int(i),bank[i].tolist(),round(value[i],3)) for i in ix])
# Centering within each quad removes the shared dog/cat component from weight signatures.
for q in ([0,1,3,4],[2,5,6,7]):
    a=W['fc2_w'][q];a=a-a.mean(0)
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    print('Within-quad fc2 cosine',q, '\n',np.round(a@a.T,3))
