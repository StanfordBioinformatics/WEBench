# WHY: Bound small-amplitude preactivations and tanh remainders over the entire bounded input domain using weight-matrix powers, not network execution.
import numpy as np
D=np.load('/work/linear_blocks.npz')
for p in ['A','B']:
    M,J,q,K,U,b,z=[D[p+'_'+k] for k in ['M','J','q','K','U','b','z']]
    n=len(z); P=np.eye(n)
    hbound=np.zeros(n); ubound=np.sum(np.abs(U),axis=1)+np.abs(b)
    impulse_gain=np.zeros((n,n))
    state_gain=np.zeros((n,n))
    for k in range(2048):
        hbound+=np.sum(np.abs(P@J),axis=1)+np.abs(P@q)
        ubound+=np.sum(np.abs(K@P@J),axis=1)+np.abs(K@P@q)
        impulse_gain+=np.abs(K@P)*((1-z)[None,:])
        state_gain+=np.abs(P)*((1-z)[None,:])
        P=M@P
    print(p,'linear state envelope min/median/max',np.min(hbound),np.median(hbound),np.max(hbound))
    print('linear preactivation envelope min/median/max',np.min(ubound),np.median(ubound),np.max(ubound))
    v=ubound.copy()
    success=False
    for i in range(1000):
        nv=ubound+impulse_gain@(v**3/3)
        if np.max(nv)>10: break
        if np.max(np.abs(nv-v))<1e-13:
            success=True; v=nv;break
        v=nv
    print('uniform nonlinear enclosure converged',success,'iterations',i,'maximum',v.max())
    if success:
        print('state remainder envelope max',np.max(state_gain@(v**3/3)))
    print('input-limited one-step cubic bound max',np.max(ubound**3/3))
