# WHY: Build a MILP maximizing y_A(x) - y_B(x) over the box [-0.625,0.625]^16 with exact big-M bounds derived from interval arithmetic, solve with scipy MILP, and inspect the optimal value and point.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
BOX=0.625

def bigMs(N):
    n=net[N]
    # layer1 bounds
    s1=np.abs(n['W1']).sum(axis=1)
    ub1=n['b1']+BOX*s1; lb1=n['b1']-BOX*s1
    dead1=ub1<=0; act1=lb1>=0
    u1=np.maximum(ub1,0)  # h1 <= u1 for ambiguous
    # h1 upper bounds: active -> exact value ub1; ambiguous -> max(ub1,0); dead -> 0
    h1ub=np.where(dead1,0.0,np.maximum(ub1,0.0)); h1lb=np.where(act1,lb1,0.0)
    # pre2 bounds
    ub2=n['b2']+n['W2'].clip(min=0)@h1ub + n['W2'].clip(max=0)@h1lb
    lb2=n['b2']+n['W2'].clip(min=0)@h1lb + n['W2'].clip(max=0)@h1ub
    dead2=ub2<=0; act2=lb2>=0
    h2ub=np.where(dead2,0.0,np.maximum(ub2,0.0)); h2lb=np.where(act2,lb2,0.0)
    ub3=n['b3']+n['W3'].clip(min=0)@h2ub + n['W3'].clip(max=0)@h2lb
    lb3=n['b3']+n['W3'].clip(min=0)@h2lb + n['W3'].clip(max=0)@h2ub
    return dict(ub1=ub1,lb1=lb1,dead1=dead1,act1=act1,h1ub=h1ub,h1lb=h1lb,
                ub2=ub2,lb2=lb2,dead2=dead2,act2=act2,h2ub=h2ub,h2lb=h2lb,
                ub3=ub3,lb3=lb3)

MA=bigMs('A'); MB=bigMs('B')
# variables: x(16), hA1(256), hB1(256), hA2(256), hB2(256), hA3(256), hB3(256), and binaries.
# For each unit: if dead -> h fixed 0 (no binary). If active -> h = pre (linear equality, no binary). If ambiguous -> h in [0, u] with binary and relu constraints.
def unit_setup(N, M, l):
    n=net[N]
    amb = ~M[f'dead{l}'] & ~M[f'act{l}']
    return amb

ambA1=unit_setup('A',MA,1); ambB1=unit_setup('B',MB,1)
ambA2=unit_setup('A',MA,2); ambB2=unit_setup('B',MB,2)
ambA3=~MA['ub3'].le(0)&~MA['lb3'].ge(0) if 'ub3' in MA else None
print('ambiguous counts A l1',ambA1.sum(),'A l2',ambA2.sum())
print('ambiguous counts B l1',ambB1.sum(),'B l2',ambB2.sum())
print('A l3 dead',(MA['ub3']<=0).sum(),'active',(MA['lb3']>=0).sum())
print('B l3 dead',(MB['ub3']<=0).sum(),'active',(MB['lb3']>=0).sum())
