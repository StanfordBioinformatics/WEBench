# WHY: Analyze saved probe logits and compare the same predeclared maps using several direct summaries.
import numpy as np
from scipy.special import softmax
pb={1:0,2:1,3:32,4:2,5:16,6:17,7:18,8:3,9:4,10:19}
np.save('/work/pass_batches.npy',np.array(list(pb.items())))
zs=[];js=[];ks=[]
for p,b in pb.items():
    z=np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(16,8)
    zs.append(z);js.extend(list(range(8))*2);ks.extend([2*b]*8+[2*b+1]*8)
z=np.concatenate(zs);j=np.array(js);k=np.array(ks)
np.savez('/work/probe_results.npz',z=z,j=j,k=k)
bank=np.load('/work/candidate_maps.npy')
for q in [[0,1,3,4],[2,5,6,7]]:
    candidates=np.unique(bank[:,q],axis=0)
    for name,sel in [('all',k>=0),('portrait',k<32),('half',(k>=32)&(k<64)),('full',k>=64)]:
        M=np.array([z[sel&(j==b)].mean(0) for b in q])[:,q]
        P=np.array([softmax(z[sel&(j==b)][:,q],axis=1).mean(0) for b in q])
        print(q,name,'logit matrix:\n',np.round(M,3))
        for metric,B in [('logit',M),('quad probability',P)]:
            vals=[]
            for c in candidates:
                ix=[q.index(int(u)) for u in c]
                vals.append(B[np.arange(4),ix].sum())
            order=np.argsort(vals)[-5:][::-1]
            print(metric,[(candidates[t].tolist(),round(vals[t],4)) for t in order])
