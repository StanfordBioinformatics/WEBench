# WHY: Summarize recorded diagnostics and verify the final artifact; no network is evaluated or fitted.
import numpy as np, json, hashlib
M=json.load(open('/work/design.json'))
N=np.load('/work/normalized_source.npz')
summary={}
for p in (1,2):
    R=np.load(f'/work/pass_{p}.npz')
    diff=R['answer__outputs']-R['source__outputs']
    S=R['source__state']/N['scale'][None,None,:]
    G=R['answer__state']
    result=dict(max_error=float(np.max(abs(diff))),
                per_output=np.max(abs(diff),axis=(0,1)).tolist(),
                per_sequence=np.max(abs(diff),axis=(1,2)).tolist(),
                rms=float(np.sqrt(np.mean(diff*diff))),
                automaton_error=float(np.max(abs(G[:,:,:16]-S[:,:,M['auto']]))))
    for name,src in [('p1',12),('p2',21)]:
        result[name+'_error']=float(np.max(abs(G[:,:,M[name]]-S[:,:,src])))
        result[name+'_events']=int(np.count_nonzero(S[:,:,src]))
    print("PASS",p,result)
    summary[str(p)]=result
with open('/work/diagnostic_summary.json','w') as f:json.dump(summary,f,indent=2)
Q=np.load('/work/answer.npz')
print("Final keys:",Q.files)
print("Final SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print("Maximum tensor magnitude:",max(np.max(abs(Q[k])) for k in Q.files))
