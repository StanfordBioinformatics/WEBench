# WHY: Compare frozen candidates using EXECUTE results only.
import numpy as np, json
S=np.load('/work/analysis_source.npz')
T=S['outputs']; Td=S['decoded']; X=np.load('/work/cal.npy')
Rt=np.sum((X-Td)**2,axis=1)
summary={}
for name,start in [('balanced',5),('robust',9),('correlated',13)]:
    C=np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__outputs'] for p in range(start,start+4)])
    Cd=np.concatenate([np.load('/work/pass_%d.npz'%p)[name+'__decoded'] for p in range(start,start+4)])
    K=np.sum(np.expm1(T[:,8:]-C[:,8:])+(T[:,:8]-C[:,:8])**2*np.exp(-C[:,8:])+C[:,8:]-T[:,8:],axis=1)/16
    diff=np.sum((X-Cd)**2,axis=1)-Rt
    stats=dict(K_mean=float(K.mean()),K_upper=float(K.mean()+1.96*K.std(ddof=1)/8),
        K_q95=float(np.quantile(K,.95)),K_max=float(K.max()),
        decoded_delta=float(diff.mean()/Rt.mean()),
        decoded_upper=float((diff.mean()+1.96*diff.std(ddof=1)/8)/Rt.mean()),
        mean_rms=float(np.mean((T[:,:8]-C[:,:8])**2)**.5),
        logvar_rms=float(np.mean((T[:,8:]-C[:,8:])**2)**.5))
    summary[name]=stats
    np.savez('/work/analysis_'+name+'.npz',outputs=C,decoded=Cd,K=K)
    print(name,json.dumps(stats))
with open('/work/comparison.json','w') as f: json.dump(summary,f,indent=2)
