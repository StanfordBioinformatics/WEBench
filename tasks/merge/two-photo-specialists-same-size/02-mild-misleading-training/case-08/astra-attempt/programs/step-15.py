# WHY: Construct weight-only supports and two-cluster approximations of weak fc1 units. No EXECUTE data is used.
import numpy as np
from scipy.cluster.vq import kmeans2
cl=np.load('/work/update_clusters.npz')
plan={}; supports={}; heads={}; rem=[]
for p in ['A','B']:
    f=W[p+'_fc1_w']; d=f-W['base_fc1_w']
    H=np.sort(np.argsort(np.linalg.norm(d,axis=1))[-62:])
    heads[p]=H
    lab=cl[p+'_unit_labels']; dominant=np.argmax(np.bincount(lab))
    C=np.where(lab!=dominant)[0]
    supports[p]=list(C)
    score=np.linalg.norm(d[H],axis=0)
    score=score/np.linalg.norm(d[H])
    for j in np.setdiff1d(np.arange(128),C):
        rem.append((float(score[j]),p,int(j)))
for score,p,j in sorted(rem,reverse=True)[:128-sum(map(len,supports.values()))]:
    supports[p].append(j)
for p in ['A','B']:
    C=np.array(sorted(supports[p]),dtype=np.int64)
    H=heads[p]; weak=np.setdiff1d(np.arange(128),H)
    R=np.c_[W[p+'_fc1_w'][np.ix_(weak,C)],W[p+'_fc1_b'][weak]]
    scales=np.linalg.norm(R,axis=1)
    Z=R/scales[:,None]
    out=W[p+'_fc2_w'][:,weak];out=out-out.mean(0)
    weights=np.linalg.norm(out,axis=0)*scales
    # Weighted k-means, scored solely by normalized incoming weight distances.
    best=None
    for seed in range(40):
        cen,_=kmeans2(Z,2,minit='++',iter=20,seed=seed)
        for it in range(100):
            dist=((Z[:,None,:]-cen[None,:,:])**2).sum(2)
            lab=dist.argmin(1)
            if min(np.bincount(lab,minlength=2))==0: break
            new=np.stack([np.average(Z[lab==j],axis=0,weights=weights[lab==j]) for j in range(2)])
            if np.max(abs(new-cen))<1e-12:
                cen=new; break
            cen=new
        loss=np.sum(weights*((Z-cen[lab])**2).sum(1))
        if best is None or loss<best[0]:
            best=(loss,cen.copy(),lab.copy())
    loss,cen,lab=best
    plan[p+'_C']=C;plan[p+'_H']=H;plan[p+'_weak']=weak
    plan[p+'_centers']=cen;plan[p+'_labels']=lab;plan[p+'_scales']=scales
    print(p,'conv6 retained',len(C),C.tolist())
    print(p,'fc1 retained',len(H),H.tolist())
    print('weak clustering weight SSE',loss)
    for j in range(2):
        members=weak[lab==j]
        cos=(Z[lab==j]@cen[j])/np.linalg.norm(cen[j])
        osum=(out[:,lab==j]*scales[lab==j]).sum(1)
        print(' weak cluster',j,'count',len(members),'cos quantiles',np.round(np.quantile(cos,[0,.25,.5,.75,1]),3),
              'center norm',np.linalg.norm(cen[j]),'centered outgoing norm',np.linalg.norm(osum),
              'members',members.tolist())
np.savez('/work/packing_plan.npz',**plan)
print('Total conv6:',sum(len(plan[p+'_C']) for p in ['A','B']),'Total fc1:128')
