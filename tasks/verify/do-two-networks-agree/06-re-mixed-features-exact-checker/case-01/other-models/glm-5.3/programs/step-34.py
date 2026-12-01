# WHY: Fix the layer-3 ambiguity computation and print the MILP sizes. Then build the full MILP.
import numpy as np

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
BOX=0.625
def bigMs(N):
    n=net[N]
    s1=np.abs(n['W1']).sum(axis=1)
    ub1=n['b1']+BOX*s1; lb1=n['b1']-BOX*s1
    dead1=ub1<=0; act1=lb1>=0
    h1ub=np.where(dead1,0.0,np.maximum(ub1,0.0)); h1lb=np.where(act1,lb1,0.0)
    ub2=n['b2']+n['W2'].clip(min=0)@h1ub + n['W2'].clip(max=0)@h1lb
    lb2=n['b2']+n['W2'].clip(min=0)@h1lb + n['W2'].clip(max=0)@h1ub
    dead2=ub2<=0; act2=lb2>=0
    h2ub=np.where(dead2,0.0,np.maximum(ub2,0.0)); h2lb=np.where(act2,lb2,0.0)
    ub3=n['b3']+n['W3'].clip(min=0)@h2ub + n['W3'].clip(max=0)@h2lb
    lb3=n['b3']+n['W3'].clip(min=0)@h2lb + n['W3'].clip(max=0)@h2ub
    return dict(ub1=ub1,lb1=lb1,dead1=dead1,act1=act1,h1ub=h1ub,h1lb=h1lb,
                ub2=ub2,lb2=lb2,dead2=dead2,act2=act2,h2ub=h2ub,h2lb=h2lb,
                ub3=ub3,lb3=lb3,dead3=ub3<=0,act3=lb3>=0)
MA=bigMs('A'); MB=bigMs('B')
ambA1=~MA['dead1']&~MA['act1']; ambB1=~MB['dead1']&~MB['act1']
ambA2=~MA['dead2']&~MA['act2']; ambB2=~MB['dead2']&~MB['act2']
ambA3=~MA['dead3']&~MA['act3']; ambB3=~MB['dead3']&~MB['act3']
print('A: l1 amb',ambA1.sum(),'l2 amb',ambA2.sum(),'l3 amb',ambA3.sum())
print('B: l1 amb',ambB1.sum(),'l2 amb',ambB2.sum(),'l3 amb',ambB3.sum())
print('A h1ub max',MA['h1ub'].max(),'A h2ub max',MA['h2ub'].max())
print('B h1ub max',MB['h1ub'].max(),'B h2ub max',MB['h2ub'].max())
