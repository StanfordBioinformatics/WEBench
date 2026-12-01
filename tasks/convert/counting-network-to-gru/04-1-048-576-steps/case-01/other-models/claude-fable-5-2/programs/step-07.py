# WHY: analyze EXECUTE pass 1: compare candidate outputs with source outputs at every step, and check the candidate's digital units are exactly 0/1
import numpy as np, json
np.set_printoptions(linewidth=250, precision=6, suppress=False)
R = np.load('/work/pass_1.npz')
print(R.files)
ys, yc = R['source__outputs'], R['cand_main__outputs']
hc = R['cand_main__state']
d = np.abs(ys-yc)
print('max abs diff overall', d.max())
print('max per output', d.max(axis=(0,1)))
print('max per sequence', d.max(axis=(1,2)))
bad = np.argwhere(d > 1e-4)
print('number of (seq,t,out) above 1e-4:', len(bad))
if len(bad): print(bad[:40])
idx = json.load(open('/work/idx_main.json'))
dig = [v for k,v in idx.items() if k.startswith('e') or k.startswith('c1_') or k.startswith('c2_') or k in ('a','P1','P2')]
hd = hc[:,:,dig]
print('digital units exactly 0/1:', np.all((hd==0)|(hd==1)))
print('sum of e units per step min/max:', hc[:,:,:16].sum(-1).min(), hc[:,:,:16].sum(-1).max())
print('P1 pulses per sequence (cand):', hc[:,:,idx['P1']].sum(1))
print('P1 pulses per sequence (source, from y2):', ((-0.5-ys[:,:,2])/2).sum(1))
print('P2 pulses (cand):', hc[:,:,idx['P2']].sum(1))
c2 = sum((hc[:,:,idx['c2_%d'%k]]*(1<<k)) for k in range(8))
print('counter2 unit pattern value at end per seq (raw unit code):', c2[:,-1])
print('unused units all zero:', np.all(hc[:,:,43:]==0))
print('first steps y source vs cand seq0:'); print(ys[0,:8]); print(yc[0,:8])
