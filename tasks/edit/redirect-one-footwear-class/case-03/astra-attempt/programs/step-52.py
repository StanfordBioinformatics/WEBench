# WHY: Compare saved results for already-built candidates, copy the unchanged selected file, and organize remaining checks.
import numpy as np, shutil, hashlib, json
r=np.load('/work/reference.npz');panel=r['panel'];src=r['outputs'];sp=r['pred']
runs={'carrier_consensus':[14,15,16,17],
      'carrier_anchor':[18,19,20,21],
      'lowshoe_105':[26,30,31,32],
      'lowshoe_union':[29,33,34,35]}
summary={}
for name,passes in runs.items():
    y=np.concatenate([np.load(f'/work/pass_{p}.npz')[name+'__outputs'] for p in passes])
    pred=y.argmax(1);ref=sp[panel];merged=ref==5
    summary[name]={'source5_to7':int(np.sum((pred==7)&merged)),'source5_count':int(merged.sum()),
                   'other_agreement':int(np.sum((pred==ref)&~merged)),'other_count':int((~merged).sum()),
                   'nonfinite':int(np.sum(~np.isfinite(y)))}
    print(name,summary[name])
    if name=='lowshoe_union':
        full=np.full((200,10),np.nan);full[panel]=y
        np.save('/work/selected_practice_outputs.npy',full)
shutil.copyfile('/work/lowshoe_union.npz','/work/answer.npz')
remaining=np.setdiff1d(np.arange(200),panel)
np.save('/work/remaining_indices.npy',remaining)
print('remaining count',len(remaining))
for i in range(0,len(remaining),16):print(i//16,remaining[i:i+16].tolist())
print('answer sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
with open('/work/comparison_summary.json','w') as f:json.dump(summary,f,indent=2)
