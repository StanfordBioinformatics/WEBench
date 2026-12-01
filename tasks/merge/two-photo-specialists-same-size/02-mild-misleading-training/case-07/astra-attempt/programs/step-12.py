# WHY: Construct a fixed merge from weight geometry and algebraic ReLU folding, without fitting to EXECUTE results.
import numpy as np, json
src={k:np.array(v,dtype=np.float64) for k,v in W.items()}
merged={k[5:]:v.copy() for k,v in src.items() if k.startswith('base_')}
merged['conv6_w']=np.zeros((128,128,7,1),dtype=np.float64)
merged['conv6_b']=np.zeros(128,dtype=np.float64)
merged['attn_q']=np.zeros(128,dtype=np.float64)
merged['fc1_w']=np.zeros((128,128),dtype=np.float64)
merged['fc1_b']=np.zeros(128,dtype=np.float64)
merged['fc2_w']=np.zeros((16,128),dtype=np.float64)
merged['fc2_b']=np.zeros(16,dtype=np.float64)
stats={}
all_cost=[]
for t,p in enumerate(['A','B']):
    c=src[p+'_conv6_w'].reshape(128,-1)
    basec=src['base_conv6_w'].reshape(128,-1)
    d=np.column_stack([c-basec,src[p+'_conv6_b']-src['base_conv6_b']])
    suppress=np.median(d,axis=0)
    suppress/=np.linalg.norm(suppress)
    cos=d@suppress/np.linalg.norm(d,axis=1)
    keep=np.sort(np.argsort(cos,kind='stable')[:64])
    merged['conv6_w'][t*64:(t+1)*64]=src[p+'_conv6_w'][keep]
    merged['conv6_b'][t*64:(t+1)*64]=src[p+'_conv6_b'][keep]
    f=src[p+'_fc1_w'][:,keep]
    o=src[p+'_fc2_w']-src[p+'_fc2_w'].mean(0,keepdims=True)
    ob=src[p+'_fc2_b']-src[p+'_fc2_b'].mean()
    core=np.maximum(src[p+'_fc1_w'].sum(0),0)*np.maximum(
        np.sum(c*c,axis=1)-np.sum(basec*basec,axis=1),0)
    core=core[keep]
    core/=np.linalg.norm(core)
    signed=f@core
    norm=np.sqrt(np.sum(f*f,axis=1)+src[p+'_fc1_b']**2)
    orth=np.sqrt(np.maximum(norm**2-signed**2,1e-15))
    outnorm=np.linalg.norm(o,axis=0)
    # Low cost means a strong sign direction relative to outgoing influence and orthogonal weight energy.
    cost=outnorm*norm*orth/(np.abs(signed)+1e-12)
    stats[p]={'keep':keep,'f':f,'o':o,'ob':ob,'signed':signed,'cost':cost}
    all_cost.extend([(float(cost[i]),t,i) for i in range(128)])
# Reserve 16 carrier units; retain the 112 most uncertain/influential nonlinear branches globally.
nonlinear=sorted(all_cost,reverse=True)[:112]
retained={(t,i) for _,t,i in nonlinear}
metadata={}
cursor=16
for t,p in enumerate(['A','B']):
    a=stats[p]; keep=a['keep']; f=a['f']; o=a['o']
    retain=np.array([i for i in range(128) if (t,i) in retained],dtype=int)
    folded=np.array([i for i in range(128) if (t,i) not in retained],dtype=int)
    pos=folded[a['signed'][folded]>=0]
    neg=folded[a['signed'][folded]<0]
    L=o[:,pos]@f[pos]
    # Adding a common affine function to all eight group logits leaves their argmax unchanged.
    carriers=L-L.min(0,keepdims=True)
    merged['fc1_w'][8*t:8*(t+1),64*t:64*(t+1)]=carriers
    merged['fc2_w'][8*t:8*(t+1),8*t:8*(t+1)]=np.eye(8)
    merged['fc2_b'][8*t:8*(t+1)]=a['ob']+o[:,pos]@src[p+'_fc1_b'][pos]
    for i in retain:
        merged['fc1_w'][cursor,64*t:64*(t+1)]=f[i]
        merged['fc1_b'][cursor]=src[p+'_fc1_b'][i]
        merged['fc2_w'][8*t:8*(t+1),cursor]=o[:,i]
        cursor+=1
    metadata[p]={'conv6_keep':keep.tolist(),'fc1_keep':retain.tolist(),
                 'fc1_linear':pos.tolist(),'fc1_zero':neg.tolist()}
    print(p,'conv6',len(keep),'fc1 nonlinear/linear/zero',len(retain),len(pos),len(neg))
    print('conv6 keep',keep.tolist())
    print('fc1 linear',pos.tolist())
    print('fc1 zero',neg.tolist())
assert cursor==128
np.savez('/work/geometric_merge.npz',**merged)
np.savez('/work/answer.npz',**merged)
with open('/work/geometric_merge_design.json','w') as f:
    json.dump(metadata,f,indent=2)
print('Saved fixed candidate; largest magnitude',max(np.max(np.abs(a)) for a in merged.values()))
