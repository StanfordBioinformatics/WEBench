# WHY: Summarize EXECUTE-only diagnostics and audit the saved tensor construction; do not run or fit any network.
import numpy as np, json, hashlib
with open('/work/final_design.json') as f: design=json.load(f)
candidate=np.load('/work/answer.npz')
for k in range(1,6):
    for suffix in ['w','b']:
        name=f'conv{k}_{suffix}'
        assert np.array_equal(candidate[name],W['base_'+name])
assert np.array_equal(candidate['attn_q'],W['base_attn_q'])
records=[np.load(f'/work/pass_{j}.npz') for j in range(2,9)]
summary={}
for group,p in enumerate(['A','B']):
    cidx=np.array(design[p]['conv6'])
    hidx=np.array(design[p]['fc1'])
    sl=slice(group*64,(group+1)*64)
    ol=slice(group*8,(group+1)*8)
    assert np.array_equal(candidate['conv6_w'][sl],W[p+'_conv6_w'][cidx])
    assert np.array_equal(candidate['conv6_b'][sl],W[p+'_conv6_b'][cidx])
    assert np.array_equal(candidate['fc1_w'][sl,sl],W[p+'_fc1_w'][np.ix_(hidx,cidx)])
    assert np.array_equal(candidate['fc1_b'][sl],W[p+'_fc1_b'][hidx])
    assert np.array_equal(candidate['fc2_w'][ol,sl],W[p+'_fc2_w'][:,hidx])
    assert np.array_equal(candidate['fc2_b'][ol],W[p+'_fc2_b'])
    ref=np.concatenate([r[p+'__outputs'] for r in records])
    got=np.concatenate([r['answer__outputs'][:,ol] for r in records])
    e=got-ref
    e-=e.mean(axis=1,keepdims=True)
    agreement=got.argmax(1)==ref.argmax(1)
    pool_error=max(float(np.max(np.abs(r['answer__pooled'][:,sl]-r[p+'__pooled'][:,cidx]))) for r in records)
    print(p,'prediction agreement:',int(agreement.sum()),'/',len(agreement))
    print('centered logit error RMS:',float(np.sqrt(np.mean(e**2))))
    print('per-image maximum centered error quantiles:',np.quantile(np.max(np.abs(e),axis=1),[0,.5,.9,1]))
    print('retained pooled max error:',pool_error)
    print('disagreeing image indices:',np.where(~agreement)[0])
    summary[p]={'agreement':int(agreement.sum()),'count':len(agreement),
                'centered_logit_rms':float(np.sqrt(np.mean(e**2))),
                'centered_logit_max':float(np.max(np.abs(e))),
                'retained_pool_max_error':pool_error}
assert np.all(candidate['fc1_w'][:64,64:]==0)
assert np.all(candidate['fc1_w'][64:,:64]==0)
assert np.all(candidate['fc2_w'][:8,64:]==0)
assert np.all(candidate['fc2_w'][8:,:64]==0)
with open('/work/diagnostic_summary.json','w') as f: json.dump(summary,f,indent=2)
with open('/work/answer.npz','rb') as f: print('answer SHA256:',hashlib.sha256(f.read()).hexdigest())
print('Structural audit passed. No answer weights changed during diagnostics.')
