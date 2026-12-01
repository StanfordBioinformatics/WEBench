# WHY: Optimize a stated weight-space reconstruction objective; no examples or EXECUTE results enter this calculation.
import numpy as np, json
C=[]; importance=[]; cosines=[]
for p in ['A','B']:
    c=np.column_stack([W[p+'_conv6_w'].reshape(128,-1),W[p+'_conv6_b']])
    base=np.column_stack([W['base_conv6_w'].reshape(128,-1),W['base_conv6_b']])
    delta=c-base
    s=np.median(delta,axis=0); s/=np.linalg.norm(s)
    cosine=delta@s/np.linalg.norm(delta,axis=1)
    # Fourth power separates largely suppressive rows from task-specific departures.
    # Column energy accounts for downstream weight sensitivity.
    imp=np.maximum(1-cosine,1e-6)**4*np.sum(W[p+'_fc1_w']**2,axis=0)
    C.append(c); importance.append(imp); cosines.append(cosine)
a,b=C; wa,wb=importance
norma=np.sum(a*a,axis=1); normb=np.sum(b*b,axis=1)
share=(wa[:,None]*a+wb[:,None]*b)/(wa+wb)[:,None]
share_cost=wa*wb/(wa+wb)*np.sum((a-b)**2,axis=1)
# Options: omit both, A only, B only, one shared filter, two exact filters.
cost=np.stack([wa*norma+wb*normb,wb*normb,wa*norma,share_cost,np.zeros(128)],axis=1)
width=np.array([0,1,1,1,2])
dp=np.full((129,129),np.inf); dp[0,0]=0
back=np.full((129,129),-1,dtype=int)
for i in range(128):
    for used in range(129):
        if not np.isfinite(dp[i,used]): continue
        for option in range(5):
            new=used+int(width[option])
            if new<=128:
                value=dp[i,used]+cost[i,option]
                if value<dp[i+1,new]:
                    dp[i+1,new]=value; back[i+1,new]=option
choices=[]; used=128
for i in range(128,0,-1):
    option=int(back[i,used]); choices.append(option); used-=int(width[option])
choices=np.array(choices[::-1])
baseline=json.load(open('/work/geometric_merge_design.json'))
baseline_cost=0.
for t,p in enumerate(['A','B']):
    dropped=np.setdiff1d(np.arange(128),baseline[p]['conv6_keep'])
    baseline_cost+=np.sum(importance[t][dropped]*np.sum(C[t][dropped]**2,axis=1))
print('Objective: optimized',float(dp[-1,-1]),'exact-copy/prune baseline',float(baseline_cost))
for option,name in enumerate(['omit','A only','B only','shared','two exact']):
    ix=np.flatnonzero(choices==option)
    print(name,len(ix),ix.tolist())
for t,p in enumerate(['A','B']):
    dropped=np.flatnonzero((choices==0)|(choices==(2 if t==0 else 1)))
    print(p,'represented channels',128-len(dropped),'dropped',dropped.tolist())
np.savez('/work/conv6_weight_dp.npz',choices=choices,shared=share,
         importance=np.stack(importance),cosines=np.stack(cosines),cost=cost,objective=dp[-1,-1])
