# WHY: Write a weight-only shared-memory construction and generate public-law inputs
# for later EXECUTE validation. No network is run here.
import numpy as np
D=np.load('/work/sources.npz'); P=np.load('/work/linear_parts.npz')
S=np.load('/work/shared_basis.npz')
Q=S['Q']; Mq=Q.T@S['M']@Q; Gq=Q.T@S['G']
H=56; q=15; scale=1e-3
O=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
       b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
       V=np.zeros((8,H)),c=np.r_[D['A_c'],D['B_c']])
O['b_ih'][H:H+q]=-40
O['W_ih'][2*H:2*H+q]=scale*Gq[:,:8]
O['b_ih'][2*H:2*H+q]=scale*Gq[:,8]
O['W_hh'][2*H:2*H+q,:q]=2*Mq
lo=0; start=q
for p,ys in [('A',slice(0,4)),('B',slice(4,8))]:
    L=P[p+'_L']; N=P[p+'_N']; nn=len(N)
    Qp=Q[lo:lo+len(L)]
    dst=np.arange(start,start+nn)
    for g in range(3):
        rows=g*H+dst; src=g*64+N
        O['W_ih'][rows]=D[p+'_W_ih'][src]
        O['b_ih'][rows]=D[p+'_b_ih'][src]
        O['b_hh'][rows]=D[p+'_b_hh'][src]
        O['W_hh'][np.ix_(rows,np.arange(q))]=D[p+'_W_hh'][src][:,L]@Qp/scale
        O['W_hh'][np.ix_(rows,dst)]=D[p+'_W_hh'][src][:,N]
    O['V'][ys,:q]=D[p+'_V'][:,L]@Qp/scale
    O['V'][ys,start:start+nn]=D[p+'_V'][:,N]
    start+=nn; lo+=len(L)
np.savez('/work/shared15.npz',**O)
np.savez('/work/answer.npz',**O)
print('active units',start,'largest coefficient',max(np.max(np.abs(a)) for a in O.values()))

rng=np.random.default_rng(3405821)
X=np.zeros((160,256,8))
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            ln=int(rng.integers(8,49))
            x[t:min(t+ln,256),ch]=rng.integers(-64,65)/64
            t+=ln
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-a,a+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            ln=int(rng.integers(1,4))
            a=rng.choice([-1,1])*rng.integers(32,65)/64
            pair=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(t+ln,256),6]=a
            x[t:min(t+ln,256),7]=pair*a
            t+=ln
        else:t+=1
np.save('/work/validation_inputs.npy',X)
for b in range(32):
    np.save(f'/work/inputs_{b:02d}.npy',X[5*b:5*b+5])
print('wrote shared15.npz, answer.npz and 160 validation sequences')
