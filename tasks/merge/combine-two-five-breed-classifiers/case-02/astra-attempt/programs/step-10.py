# WHY: Calibrate group scales from parameter-product norms, without evaluating a network on any input.
import numpy as np, json
from pathlib import Path
S=np.load('/work/sources.npz')

def transpose_weight_contraction(t,w,pad,dilation=1):
    # t contains downstream weight coefficients, not activations.
    n,co,h,ww=t.shape
    ci=w.shape[1]
    r=np.zeros((n,ci,h,ww))
    for ky in range(w.shape[2]):
        for kx in range(w.shape[3]):
            dy=ky*dilation-pad[0]; dx=kx*dilation-pad[1]
            oy0=max(0,-dy); oy1=min(h,h-dy)
            ox0=max(0,-dx); ox1=min(ww,ww-dx)
            if oy1<=oy0 or ox1<=ox0: continue
            r[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx] += np.einsum(
                'nohw,oi->nihw', t[:,:,oy0:oy1,ox0:ox1], w[:,:,ky,kx], optimize=True)
    return r

def coefficient_tensor(d,source=False):
    head=d['f2_W'].copy()
    if source:
        head-=head.mean(0,keepdims=True)
        head[:,np.linalg.norm(d['f1_W'],axis=1)<.9]=0.
    t=(head@d['f1_W']).reshape(len(head),64,4,4)
    for layer,pad,dil in [('c3',(2,2),2),('c2',(2,1),1),('c1',(1,2),1)]:
        t=np.repeat(np.repeat(t,2,axis=2),2,axis=3)/4.
        t=transpose_weight_contraction(t,d[layer+'_W'],pad,dil)
    return t.reshape(len(head),-1)

reference=[]
for p in ['A','B']:
    d={k:S[p+'_'+k] for k in ['c1_W','c2_W','c3_W','f1_W','f2_W']}
    reference.append(coefficient_tensor(d,True))
ref=np.concatenate(reference)
refnorm=np.array([np.linalg.norm(x) for x in reference])
candidate={k:v.copy() for k,v in np.load('/work/bidirectional.npz').items()}
comp=coefficient_tensor(candidate)
norm=np.array([np.linalg.norm(comp[:5]),np.linalg.norm(comp[5:])])
ratios=refnorm/norm
print('Reference coefficient norms:',refnorm)
print('Merged coefficient norms:',norm)
print('Positive head scale factors:',ratios)
print('Per-class coefficient cosines:',
      np.round(np.sum(ref*comp,axis=1)/np.linalg.norm(ref,axis=1)/np.linalg.norm(comp,axis=1),4))
for q in range(2):
    candidate['f2_W'][q*5:(q+1)*5]*=ratios[q]
    candidate['f2_b'][q*5:(q+1)*5]*=ratios[q]
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in candidate.items()})
Path('/work/head_calibration.json').write_text(json.dumps(
    dict(reference_norms=refnorm.tolist(),merged_norms=norm.tolist(),scales=ratios.tolist())))
print('Saved /work/answer.npz')
