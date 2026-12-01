# WHY: Interval analysis over sub-boxes (allowed bounding analysis): classify each unit as dead (pre-activation ub<=0), active (lb>=0, affine substitution) or ambiguous, per layer, for several candidate central boxes. This determines MILP size and big-Ms for maximizing y_A - y_B.
import numpy as np

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

def analyze(N, box):
    n=net[N]
    xlo,xhi=-box,box
    # layer 1
    s1=np.abs(n['W1']).sum(axis=1)
    ub1=n['b1']+box*s1; lb1=n['b1']-box*s1
    dead1=ub1<=0; act1=lb1>=0; amb1=~(dead1|act1)
    # expressions for active layer-1 units: coeffs = W1 row, const = b1
    # layer 2
    # pre2_i = b2 + sum_j W2[i,j] h1_j
    # active part: C = W2[:,act1] @ W1[act1,:] (coeffs over x), const part: b2 + W2[:,act1]@b1[act1]
    Cx = n['W2'][:,act1] @ n['W1'][act1,:]
    c0 = n['b2'] + n['W2'][:,act1] @ n['b1'][act1]
    u1 = np.where(amb1, np.maximum(ub1,0.0), 0.0)  # upper bounds of ambiguous h1
    # bounds contribution from ambiguous h1: h in [0,u]
    # ub += sum_j max(0, W2*u) ; lb += sum_j min(0, W2*u)
    contrib = n['W2'][:,amb1]*u1[amb1][None,:]
    ub2 = c0 + box*np.abs(Cx).sum(axis=1) + contrib.clip(min=0).sum(axis=1)
    lb2 = c0 - box*np.abs(Cx).sum(axis=1) + contrib.clip(max=0).sum(axis=1)
    dead2=ub2<=0; act2=lb2>=0; amb2=~(dead2|act2)
    # expressions for active layer-2 units over (x, h1_amb):
    # coeffs over x: Cx[i]; coeffs over h1_amb: W2[i, amb1]; const c0[i]
    # layer 3
    # pre3_i = b3 + sum_j W3[i,j] h2_j; h2_j for active j: expr; ambiguous: var in [0,u2]
    Cx2 = Cx[act2]  # rows for active layer-2 units, over x
    Ch2 = n['W2'][act2][:,amb1]  # over h1_amb
    c02 = c0[act2]
    Cx3 = n['W3'][:,act2] @ Cx2
    Ch13 = n['W3'][:,act2] @ Ch2
    c03 = n['b3'] + n['W3'][:,act2] @ c02
    u2 = np.where(amb2, np.maximum(ub2,0.0), 0.0)
    contrib3 = n['W3'][:,amb2]*u2[amb2][None,:]
    ub3 = c03 + box*np.abs(Cx3).sum(axis=1) + Ch13.clip(min=0).sum(axis=1)*0 + contrib3.clip(min=0).sum(axis=1) + np.abs(Ch13).sum(axis=1)*u1[amb1].min() if False else 0
    # careful: h1_amb in [0,u1]; contribution of Ch13: sum max(0,Ch13*u1) etc.
    contrib_h1 = Ch13*u1[amb1][None,:]
    ub3 = c03 + box*np.abs(Cx3).sum(axis=1) + contrib_h1.clip(min=0).sum(axis=1) + contrib3.clip(min=0).sum(axis=1)
    lb3 = c03 - box*np.abs(Cx3).sum(axis=1) + contrib_h1.clip(max=0).sum(axis=1) + contrib3.clip(max=0).sum(axis=1)
    dead3=ub3<=0; act3=lb3>=0; amb3=~(dead3|act3)
    return dict(amb1=int(amb1.sum()),dead1=int(dead1.sum()),act1=int(act1.sum()),
                amb2=int(amb2.sum()),dead2=int(dead2.sum()),act2=int(act2.sum()),
                amb3=int(amb3.sum()),dead3=int(dead3.sum()),act3=int(act3.sum()),
                maxub2=float(np.abs(ub2).max()),maxub3=float(np.abs(ub3).max()))

for box in [1.0, 0.75, 0.625, 0.5, 0.375, 0.25]:
    ra=analyze('A',box); rb=analyze('B',box)
    print(f"box=±{box}")
    print(f"  A: l1 dead/act/amb {ra['dead1']}/{ra['act1']}/{ra['amb1']}, l2 {ra['dead2']}/{ra['act2']}/{ra['amb2']}, l3 {ra['dead3']}/{ra['act3']}/{ra['amb3']}, max|ub2|={ra['maxub2']:.3e} max|ub3|={ra['maxub3']:.3e}")
    print(f"  B: l1 dead/act/amb {rb['dead1']}/{rb['act1']}/{rb['amb1']}, l2 {rb['dead2']}/{rb['act2']}/{rb['amb2']}, l3 {rb['dead3']}/{rb['act3']}/{rb['amb3']}, max|ub2|={rb['maxub2']:.3e} max|ub3|={rb['maxub3']:.3e}")

# probe points at radii 0.625, 0.75, 1.0 (8 random unit directions each)
rng=np.random.default_rng(123)
for r,fn in [(0.625,'pr_0625'),(0.75,'pr_075'),(1.0,'pr_100')]:
    pts=[]
    for k in range(8):
        v=rng.uniform(-1,1,16); v/=np.linalg.norm(v)
        pts.append(r*v)
    np.save(f'/work/{fn}.npy', np.array(pts))
print('probes saved')
