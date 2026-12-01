# WHY: Re-derive the count-level variables from the raw weights and verify transitions.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
# FSM units and their roles (from rows):
# u17: relu(h5/2+h9/2+h14/2+4h35 + (x0-x1)/4 - 1/2)        = A'  * 1/2
# u18: relu(128h1 + h10 - 128h12 + 32h22 + h23/2 - 4x0 - 4x1) = 8*C'
# u29: relu(8h11 + 64h37 + 4h38 + 2h40 + 4x0 + 4x1 - 8)     = 8*D'
# u5:  relu(2h17 + h18/8 + h29/8 + 8h33 + (x0-x1)/2 - 1)   = B'
# Try: A = 2*u17 + u18/8 + u29/8 + 8*u33 ; B = u5+u9+u14+8u35
#      C = 16*u1 + u10/8 + 4*u22 + u23/16 ; D = u11 + 8*u37 + u38/2 + u40/4
A = 2*S[:,:,17] + S[:,:,18]/8 + S[:,:,29]/8 + 8*S[:,:,33]
B = S[:,:,5] + S[:,:,9] + S[:,:,14] + 8*S[:,:,35]
C = 16*S[:,:,1] + S[:,:,10]/8 + 4*S[:,:,22] + S[:,:,23]/16
D = S[:,:,11] + 8*S[:,:,37] + S[:,:,38]/2 + S[:,:,40]/4
for nm,v in zip("ABCD",(A,B,C,D)):
    print(nm, "values:", np.unique(np.round(v,9)), "min/max", v.min(), v.max())
# transition verification (brute force over the 16 hot units' recurrences)
import itertools
def f1(m,u): return max(m+u/2-1,0)
def f2(m,u): return max(m-u/2-1,0)
def step(st, x0, x1):
    A,B,C,D = st; d = x0-x1; s = x0+x1
    Ap = f1(A,d)+f2(C,s)+f1(D,s)+f2(C,d)
    Bp = f1(A,d)+f2(B,d)+f1(B,s)+f2(A,s)
    Cp = f2(B,s)+f2(D,d)+f1(C,s)+f1(B,s)
    Dp = f1(D,d)+f1(C,d)+f2(A,d)+f2(D,s)
    return (Ap,Bp,Cp,Dp)
# Instead: simulate the 16 FSM units directly with the exact recurrences.
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
idx = {u:p for p,u in enumerate(units)}
def sim_step(h, x0, x1):
    # h: dict unit->value
    out = {}
    out[17] = max(h[5]/2+h[9]/2+h[14]/2+4*h[35]+(x0-x1)/4-0.5,0)
    out[18] = max(128*h[1]+h[10]-128*h[12less] if False else 0,0)
    return out
print("check u17 (scale 1/2 of A):", np.unique(np.round(2*S[:,:,17],9)))
