# WHY: Independently summarize conv4 alignment through class-selective head weights and algebraic positive paths.
import numpy as np
w=np.load('/work/weights.npz'); D=np.load('/work/directions.npz')['D']
B=w['fc2_w']; Bc=B-B.mean(0)
F=w['fc1_w']; V=w['conv6_w'].sum((2,3)); U=w['conv5_w'].sum((2,3))
def ray(A, cent=True, pos=False):
    if pos: A=np.maximum(A,0)
    if cent: A=A-A.mean(0)
    R=A/np.linalg.norm(A,axis=1)[:,None]
    return np.einsum('ic,cd,id->i',R,D,R)
for startn,start in [('signed',Bc),('positive',np.maximum(Bc,0))]:
    A=start@F
    for gate in [False,True]:
        C=(np.maximum(A,0) if gate else A)@V
        C=(np.maximum(C,0) if gate else C)@U
        for pos in [False,True]:
            for cent in [False,True]:
                q=ray(C,cent,pos)
                print(startn,'gate',gate,'positive4',pos,'center',cent, np.round(q,3),'lowest',np.argsort(q)[:5].tolist())
for gated in [False,True]:
    A=(np.maximum(F,0) if gated else F)@V
    A=(np.maximum(A,0) if gated else A)@U
    for positive4 in [False,True]:
        C=np.maximum(A,0) if positive4 else A
        r=ray(C,False)
        coeff=np.maximum(Bc,0)**2
        s=coeff@r/coeff.sum(1)
        z=(Bc@r)/np.linalg.norm(Bc,axis=1)
        print('\nindividual features gated',gated,'positive4',positive4)
        print('positive squared weighted ray',np.round(s,3),'lowest',np.argsort(s)[:5].tolist())
        print('signed weighted',np.round(z,3))
        dominant=Bc.argmax(0)
        print('dominant-unit means',np.round([r[dominant==j].mean() if np.any(dominant==j) else np.nan for j in range(16)],3))
        print('dominant-unit counts',np.bincount(dominant,minlength=16))
