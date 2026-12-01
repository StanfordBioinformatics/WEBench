# WHY: analyze EXECUTE pass 3: output differences source vs submitted candidate on 8 new sequences, digital exactness, and combined automaton-table coverage over passes 1 and 3
import numpy as np, json, sys
sys.path.insert(0,'/work'); import gru_build
idx = json.load(open('/work/idx_main.json'))
R = np.load('/work/pass_3.npz'); X = np.load('/work/in2.npy')
ys, yc = R['source__outputs'], R['answer__outputs']; hs, hc = R['source__state'], R['answer__state']
d = np.abs(ys-yc)
print('max abs diff', d.max(), '| per output', d.max(axis=(0,1)), '| per seq', d.max(axis=(1,2)))
print('count above 1e-4:', int((d>1e-4).sum()))
dig = [v for k,v in idx.items() if k.startswith('e') or k.startswith('c1_') or k.startswith('c2_') or k in ('a','P1','P2')]
print('digital exactly 0/1:', np.all((hc[:,:,dig]==0)|(hc[:,:,dig]==1)))
D = gru_build.derive(W); U = W['U']
print('e-units equal source automaton units:', all(np.array_equal(hs[:,:,j]/(2*abs(U[j,0])), hc[:,:,idx['e%d'%j]]) for j in D['auto']))
print('P1 pulses per seq:', hc[:,:,idx['P1']].sum(1).astype(int))
cov = set()
for fn_in, fn_r, key in (('/work/in1.npy','/work/pass_1.npz','cand_main__state'), ('/work/in2.npy','/work/pass_3.npz','answer__state')):
    Xi = np.load(fn_in); hh = np.load(fn_r)[key]
    act = hh[:,:,:16].argmax(-1); symb = ((Xi[:,:,0]>0).astype(int)*2 + (Xi[:,:,1]>0).astype(int))
    for s in range(8):
        cov.add((-1, int(symb[s,0])))
        prev = act[s,:-1]; nxt = symb[s,1:]
        cov.update(set(zip(prev.tolist(), nxt.tolist())))
print('automaton table coverage over both passes:', len(cov), 'of 68')
print('a unit: equals 1 only at t=1:', np.all(hc[:,0,idx['a']]==1) and np.all(hc[:,1:,idx['a']]==0))
print('R3/eps vs x2(1) from t=2 on: max err', np.abs(hc[:,1:,idx['R3']]/2.0**-16 - X[:,0:1,2]).max(), ' R3 at t=1:', hc[:,0,idx['R3']])
