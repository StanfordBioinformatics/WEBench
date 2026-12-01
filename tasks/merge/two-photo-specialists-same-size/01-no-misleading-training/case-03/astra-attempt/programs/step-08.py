# WHY: Construct the fixed-width merged network using only weight-derived pruning and exact block packing.
import numpy as np, json
out={}
for k in range(1,6):
    for suffix in ['w','b']:
        name=f'conv{k}_{suffix}'
        out[name]=np.array(W['base_'+name],dtype=np.float64,copy=True)
out['attn_q']=np.array(W['base_attn_q'],dtype=np.float64,copy=True)
out['conv6_w']=np.zeros((128,128,7,1),dtype=np.float64)
out['conv6_b']=np.zeros(128,dtype=np.float64)
out['fc1_w']=np.zeros((128,128),dtype=np.float64)
out['fc1_b']=np.zeros(128,dtype=np.float64)
out['fc2_w']=np.zeros((16,128),dtype=np.float64)
out['fc2_b']=np.zeros(16,dtype=np.float64)
design={}
for group,p in enumerate(['A','B']):
    dc=(W[p+'_conv6_w']-W['base_conv6_w']).reshape(128,-1)
    df=W[p+'_fc1_w']-W['base_fc1_w']
    db=W[p+'_fc1_b']-W['base_fc1_b']
    suppression=dc.mean(axis=1)
    downstream=np.linalg.norm(df,axis=0)
    primary_c=np.argsort(-downstream,kind='stable')[:40]
    rest_c=np.setdiff1d(np.arange(128),primary_c)
    keep_c=np.sort(np.r_[primary_c,rest_c[np.argsort(-suppression[rest_c],kind='stable')[:24]]])
    update=np.sqrt(np.sum(df**2,axis=1)+db**2)
    primary_h=np.argsort(-update,kind='stable')[:56]
    rest_h=np.setdiff1d(np.arange(128),primary_h)
    carriers=np.argsort(-suppression,kind='stable')[:3]
    alignment=W[p+'_fc1_w'][:,carriers].sum(axis=1)
    positive=rest_h[alignment[rest_h]>=0]
    positive=positive[np.argsort(-update[positive],kind='stable')[:8]]
    chosen_h=np.r_[primary_h,positive]
    rest_h=np.setdiff1d(np.arange(128),chosen_h)
    keep_h=np.sort(np.r_[chosen_h,rest_h[np.argsort(-update[rest_h],kind='stable')[:64-len(chosen_h)]]])
    assert len(keep_c)==len(keep_h)==64
    cs=slice(group*64,(group+1)*64)
    hs=slice(group*64,(group+1)*64)
    os=slice(group*8,(group+1)*8)
    out['conv6_w'][cs]=W[p+'_conv6_w'][keep_c]
    out['conv6_b'][cs]=W[p+'_conv6_b'][keep_c]
    out['fc1_w'][hs,cs]=W[p+'_fc1_w'][np.ix_(keep_h,keep_c)]
    out['fc1_b'][hs]=W[p+'_fc1_b'][keep_h]
    out['fc2_w'][os,hs]=W[p+'_fc2_w'][:,keep_h]
    out['fc2_b'][os]=W[p+'_fc2_b']
    design[p]={'conv6':keep_c.tolist(),'fc1':keep_h.tolist(),'carrier_indices':carriers.tolist()}
    print(p,'conv6 retained',keep_c)
    print(p,'fc1 retained',keep_h)
    print(p,'positive-alignment guards',positive)
assert len(out)==19
for k,v in out.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**out)
with open('/work/final_design.json','w') as f:
    json.dump(design,f,indent=2)
print('Saved /work/answer.npz; all source arrays left unchanged.')
