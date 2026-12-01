# WHY: analyze EXECUTE pass 4: check that all gates of the used units are exactly 0 or 1 (exact holds / exact digital logic), that outputs are reproducible versus pass 3, and that register units change only when their gate opens
import numpy as np, json
idx = json.load(open('/work/idx_main.json')); inv = {v:k for k,v in idx.items()}
R = np.load('/work/pass_4.npz'); R3p = np.load('/work/pass_3.npz')
h, z, r, n, y = R['answer__state'], R['answer__update_gate'], R['answer__reset_gate'], R['answer__new_gate'], R['answer__outputs']
print('outputs identical to pass 3 run:', np.array_equal(y, R3p['answer__outputs']))
used = sorted(idx.values())
print('update gates exactly 0/1 for used units:', np.all((z[:,:,used]==0)|(z[:,:,used]==1)))
rused = [u for u in used if inv[u]!='d0']      # d0 has no hidden-side term; its reset gate is irrelevant
print('reset gates exactly 0/1 for used units (except d0):', np.all((r[:,:,rused]==0)|(r[:,:,rused]==1)), '| d0 reset gate values:', np.unique(r[:,:,idx['d0']]))
print('unused units: z', np.unique(z[:,:,43:]), 'r', np.unique(r[:,:,43:]), 'n', np.unique(n[:,:,43:]), 'h', np.unique(h[:,:,43:]))
for name in ('R1','R2','R3'):
    u = idx[name]
    zz = z[:,:,u]; hh = h[:,:,u]
    prev = np.concatenate([np.zeros((8,1)), hh[:,:-1]], axis=1)
    held_ok = np.all(hh[zz==1]==prev[zz==1]); load_ok = np.all(hh[zz==0]==n[:,:,u][zz==0])
    print(name, ': opens', int((zz==0).sum()), 'times; exact hold when z=1:', held_ok, '; equals candidate value when z=0:', load_ok)
dig = [v for k,v in idx.items() if k.startswith('e') or k.startswith('c1_') or k.startswith('c2_') or k in ('a','P1','P2')]
print('digital new-gate values exactly 0/1:', np.all((n[:,:,dig]==0)|(n[:,:,dig]==1)))
print('max |analog unit| :', np.abs(h[:,:,[idx[k] for k in ('d0','d1','d2','d3','d4','d5','g6','R1','R2','R3')]]).max(), ' (eps = %g)'%2.0**-16)
