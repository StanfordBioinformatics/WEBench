# WHY: Solve a conservative weight-only capacity allocation; sharing is charged without a silence discount.
import numpy as np,json
C=[]; sensitivity=[]; prior=[]; dropcost=[]
for p in ['A','B']:
    c=np.column_stack([W[p+'_conv6_w'].reshape(128,-1),W[p+'_conv6_b']])
    base=np.column_stack([W['base_conv6_w'].reshape(128,-1),W['base_conv6_b']])
    delta=c-base
    s=np.median(delta,axis=0); s/=np.linalg.norm(s)
    cosine=delta@s/np.linalg.norm(delta,axis=1)
    q=np.sum(W[p+'_fc1_w']**2,axis=0)
    pr=np.maximum(1-cosine,1e-6)**4
    # For a nonnegative augmented input u, ReLU(c.u) <= c_+.u.
    dc=pr*q*np.sum(np.maximum(c,0)**2,axis=1)
    C.append(c); sensitivity.append(q); prior.append(pr); dropcost.append(dc)
a,b=C; qa,qb=sensitivity; da,db=dropcost
share=(qa[:,None]*a+qb[:,None]*b)/(qa+qb)[:,None]
sharecost=qa*qb/(qa+qb)*np.sum((a-b)**2,axis=1)
cost=np.stack([da+db,db,da,sharecost,np.zeros(128)],axis=1)
width=np.array([0,1,1,1,2])
dp=np.full((129,129),np.inf); dp[0,0]=0
back=np.full((129,129),-1,dtype=int)
for i in range(128):
    for used in range(129):
        if not np.isfinite(dp[i,used]): continue
        for option in range(5):
            new=used+int(width[option])
            if new<=128 and dp[i,used]+cost[i,option]<dp[i+1,new]:
                dp[i+1,new]=dp[i,used]+cost[i,option];back[i+1,new]=option
choices=[];used=128
for i in range(128,0,-1):
    option=int(back[i,used]);choices.append(option);used-=int(width[option])
choices=np.array(choices[::-1])
base_design=json.load(open('/work/geometric_merge_design.json'))
old=np.load('/work/conv6_weight_dp.npz')
oldcost=sum(cost[i,int(old['choices'][i])] for i in range(128))
baseline_cost=sum(dropcost[t][np.setdiff1d(np.arange(128),base_design[p]['conv6_keep'])].sum()
                  for t,p in enumerate(['A','B']))
print('Conservative weight objective: optimum',dp[-1,-1],
      'copy/prune baseline',baseline_cost,'previous sharing allocation',oldcost)
for option,name in enumerate(['omit','A only','B only','shared','two exact']):
    ix=np.flatnonzero(choices==option)
    print(name,len(ix),ix.tolist())
for t,p in enumerate(['A','B']):
    dropped=np.flatnonzero((choices==0)|(choices==(2 if t==0 else 1)))
    print(p,'represented channels',128-len(dropped),'dropped',dropped.tolist())
np.savez('/work/conservative_conv6_dp.npz',choices=choices,shared=share,
         sensitivity=np.stack(sensitivity),prior=np.stack(prior),
         cost=cost,objective=dp[-1,-1])
