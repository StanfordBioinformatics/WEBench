# WHY: Compute interval bounds (over the full box) for every unit of both networks, and list near-boundary units (ub slightly positive => "almost dead", lb slightly negative => "almost always active"). Such units are the likely structural cause of the localized difference, and their downstream weights determine where |D| can be large.
import numpy as np

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

def all_bounds(N):
    n=net[N]
    s1=np.abs(n['W1']).sum(axis=1)
    ub1=n['b1']+s1; lb1=n['b1']-s1
    h1ub=np.where(ub1<=0,0.0,np.maximum(ub1,0.0)); h1lb=np.where(lb1>=0,lb1,0.0)
    ub2=n['b2']+n['W2'].clip(min=0)@h1ub + n['W2'].clip(max=0)@h1lb
    lb2=n['b2']+n['W2'].clip(min=0)@h1lb + n['W2'].clip(max=0)@h1ub
    h2ub=np.where(ub2<=0,0.0,np.maximum(ub2,0.0)); h2lb=np.where(lb2>=0,lb2,0.0)
    ub3=n['b3']+n['W3'].clip(min=0)@h2ub + n['W3'].clip(max=0)@h2lb
    lb3=n['b3']+n['W3'].clip(min=0)@h2lb + n['W3'].clip(max=0)@h2ub
    return dict(lb1=lb1,ub1=ub1,lb2=lb2,ub2=ub2,lb3=lb3,ub3=ub3)

B={}
for N in ['A','B']:
    B[N]=all_bounds(N)
    b=B[N]
    for l in [1,2,3]:
        lb=b[f'lb{l}']; ub=b[f'ub{l}']
        amb=(lb<0)&(ub>0)
        # near-dead: 0 < ub <= 30 ; near-active: -30 <= lb < 0
        nd=[(i,lb[i],ub[i]) for i in range(256) if amb[i] and ub[i]<=30]
        na=[(i,lb[i],ub[i]) for i in range(256) if amb[i] and lb[i]>=-30]
        nd.sort(key=lambda t:t[1]); na.sort(key=lambda t:-t[2])
        print(f"{N} layer {l}: near-dead (ub in (0,30]) count {len(nd)}: {nd[:12]}")
        print(f"{N} layer {l}: near-active (lb in [-30,0)) count {len(na)}: {na[:12]}")
