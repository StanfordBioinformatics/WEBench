# WHY: Build a cross-layer weight-only merge, preserving channels with evidence in either trainable layer.
import numpy as np,json
merged={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith('base_')}
for name,shape in [('conv6_w',(128,128,7,1)),('conv6_b',(128,)),
                   ('fc1_w',(128,128)),('fc1_b',(128,)),
                   ('fc2_w',(16,128)),('fc2_b',(16,))]:
    merged[name]=np.zeros(shape,dtype=np.float64)
merged['attn_q']=np.zeros(128,dtype=np.float64)
stats={}; branches=[]
old=json.load(open('/work/geometric_merge_design.json'))
for t,p in enumerate(['A','B']):
    c=W[p+'_conv6_w'].reshape(128,-1)
    c0=W['base_conv6_w'].reshape(128,-1)
    d=np.column_stack([c-c0,W[p+'_conv6_b']-W['base_conv6_b']])
    suppress=np.median(d,axis=0);suppress/=np.linalg.norm(suppress)
    escape=1-d@suppress/np.linalg.norm(d,axis=1)
    df=W[p+'_fc1_w']-W['base_fc1_w']
    o=W[p+'_fc2_w']-W[p+'_fc2_w'].mean(0,keepdims=True)
    drift=np.linalg.norm(df,axis=0)
    classdrift=np.linalg.norm(o@df,axis=0)
    signals=np.stack([escape/np.median(escape),drift/np.median(drift),
                       classdrift/np.median(classdrift)])
    priority=signals.max(0)
    keep=np.sort(np.argsort(-priority,kind='stable')[:64])
    merged['conv6_w'][64*t:64*(t+1)]=W[p+'_conv6_w'][keep]
    merged['conv6_b'][64*t:64*(t+1)]=W[p+'_conv6_b'][keep]
    f=W[p+'_fc1_w'][:,keep]
    core=np.maximum(W[p+'_fc1_w'].sum(0),0)*np.maximum(np.sum(c*c,1)-np.sum(c0*c0,1),0)
    core=core[keep];core/=np.linalg.norm(core)
    signed=f@core
    norm=np.sqrt(np.sum(f*f,axis=1)+W[p+'_fc1_b']**2)
    orth=np.sqrt(np.maximum(norm**2-signed**2,1e-15))
    cost=np.linalg.norm(o,axis=0)*norm*orth/(np.abs(signed)+1e-12)
    stats[p]={'keep':keep,'f':f,'o':o,'signed':signed,'cost':cost,'priority':priority}
    branches.extend((float(cost[i]),t,i) for i in range(128))
    print(p,'new kept',np.setdiff1d(keep,old[p]['conv6_keep']).tolist(),
          'new omitted',np.setdiff1d(old[p]['conv6_keep'],keep).tolist())
    olddrop=np.setdiff1d(np.arange(128),old[p]['conv6_keep'])
    newdrop=np.setdiff1d(np.arange(128),keep)
    print('Weight-statistic omitted energy: old/new',float(np.sum(priority[olddrop]**2)),
          float(np.sum(priority[newdrop]**2)))
retain_set={(t,i) for _,t,i in sorted(branches,reverse=True)[:112]}
cursor=16; metadata={}
for t,p in enumerate(['A','B']):
    a=stats[p];f=a['f'];o=a['o']
    retain=np.array([i for i in range(128) if (t,i) in retain_set],dtype=int)
    fold=np.array([i for i in range(128) if (t,i) not in retain_set],dtype=int)
    pos=fold[a['signed'][fold]>=0];neg=fold[a['signed'][fold]<0]
    L=o[:,pos]@f[pos]
    merged['fc1_w'][8*t:8*(t+1),64*t:64*(t+1)]=L-L.min(0,keepdims=True)
    merged['fc2_w'][8*t:8*(t+1),8*t:8*(t+1)]=np.eye(8)
    merged['fc2_b'][8*t:8*(t+1)]=W[p+'_fc2_b']-W[p+'_fc2_b'].mean()+o[:,pos]@W[p+'_fc1_b'][pos]
    for i in retain:
        merged['fc1_w'][cursor,64*t:64*(t+1)]=f[i]
        merged['fc1_b'][cursor]=W[p+'_fc1_b'][i]
        merged['fc2_w'][8*t:8*(t+1),cursor]=o[:,i]
        cursor+=1
    metadata[p]={'conv6_keep':a['keep'].tolist(),'fc1_keep':retain.tolist(),
                 'fc1_linear':pos.tolist(),'fc1_zero':neg.tolist(),
                 'conv6_priority':a['priority'].tolist()}
    print(p,'fc1 nonlinear/linear/zero',len(retain),len(pos),len(neg))
assert cursor==128
np.savez('/work/crosslayer_merge.npz',**merged)
np.savez('/work/answer.npz',**merged)
json.dump(metadata,open('/work/crosslayer_merge_design.json','w'),indent=2)
print('Saved cross-layer candidate and answer.npz.')
