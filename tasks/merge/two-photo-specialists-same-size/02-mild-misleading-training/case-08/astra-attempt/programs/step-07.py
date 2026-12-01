# WHY: Compare weight rows on diagnostic active-channel supports and inspect update structure; no behavioral regression or optimization.
import numpy as np
r=np.load('/work/pass_1.npz')
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    d=c-W['base_conv6_w'].reshape(128,-1)
    print('\n',p,'conv6 delta row norms',np.quantile(np.linalg.norm(d,axis=1),[0,.1,.25,.5,.75,.9,1]))
    gmean=r[p+'__pooled'].mean(0)
    for t in [0,.001,.01,.05,.1,.2]:
        keep=np.where(gmean>t)[0]
        f=np.c_[W[p+'_fc1_w'][:,keep],W[p+'_fc1_b']]
        n=np.linalg.norm(f,axis=1)
        sim=f@f.T/np.outer(n,n)
        np.fill_diagonal(sim,-np.inf)
        print('threshold',t,'C count',len(keep),'fc1 nearest cosine quantiles',
              np.quantile(sim.max(1),[0,.1,.25,.5,.75,.9,1]))
    keep=np.where(gmean>.1)[0]
    f=np.c_[W[p+'_fc1_w'][:,keep],W[p+'_fc1_b']]
    print('C >.1',keep.tolist())
    print('fc1 singulars on C',np.round(np.linalg.svd(f,compute_uv=False),4))
    h=r[p+'__fc1']
    # Pure diagnostic comparison of returned vectors, not fitting.
    example=2 if p=='A' else 6
    hm=h[:,example]
    norm=np.linalg.norm(h,axis=0)
    corr=hm@h/(np.linalg.norm(hm)*np.maximum(norm,1e-20))
    inds=np.where(corr>.98)[0]
    print('similar-response rows to',example,inds.tolist())
    print('these rows centered fc2 summed',np.round((W[p+'_fc2_w']-W[p+'_fc2_w'].mean(0))[:,inds].sum(1),4))
    for i in [int(q) for q in inds[:8]]:
        j=np.argmax(f[i]@f.T/(np.linalg.norm(f[i])*np.linalg.norm(f,axis=1)) - np.eye(128)[i]*2)
        print('row',i,'norm',np.linalg.norm(f[i]),'nearest row',j,'distance',np.linalg.norm(f[i]-f[j]),
              'delta norm',np.linalg.norm(W[p+'_fc1_w'][i]-W['base_fc1_w'][i]))
