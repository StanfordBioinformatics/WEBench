# WHY: Construct the stated weight-only 16+16+16 GRU and independently generate public-law test inputs; no network is run here.
import numpy as np
D=np.load('/work/linear_parts.npz')
S=np.load('/work/shared_realization.npz')
H=48
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
         V=np.zeros((8,H)),c=np.r_[W['A_c'],W['B_c']].copy())
scale=1e-3
out['b_ih'][:16]=50.0
out['b_ih'][H:H+16]=-50.0
out['W_ih'][2*H:2*H+16]=scale*S['J']
out['W_hh'][2*H:2*H+16,:16]=S['L']
out['b_ih'][2*H:2*H+16]=scale*S['e']
for p,start,srcpart,ystart in [('A',16,slice(0,48),0),('B',32,slice(48,96),4)]:
    active=D[p+'_active']; lin=D[p+'_lin']
    Q=S['Q'][srcpart]/scale
    for g in range(3):
        dst=np.arange(start,start+16)+g*H
        src=active+g*64
        out['W_ih'][dst]=W[p+'_W_ih'][src]
        out['b_ih'][dst]=W[p+'_b_ih'][src]
        out['b_hh'][dst]=W[p+'_b_hh'][src]
        out['W_hh'][np.ix_(dst,np.arange(16))]=W[p+'_W_hh'][np.ix_(src,lin)]@Q
        out['W_hh'][np.ix_(dst,np.arange(start,start+16))]=W[p+'_W_hh'][np.ix_(src,active)]
    out['V'][ystart:ystart+4,:16]=W[p+'_V'][:,lin]@Q
    out['V'][ystart:ystart+4,start:start+16]=W[p+'_V'][:,active]
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in out.items()})
for k,v in out.items():
    print(k,v.shape,'maxabs',np.max(np.abs(v)))
rng=np.random.default_rng(610047)
n,T=128,256
x=np.zeros((n,T,8),dtype=np.float64)
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            x[i,t:min(T,t+length),ch]=value
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))/64
            if rng.random()<0.5: a=-a
            m=rng.random()
            b=a if m<0.5 else (-a if m<0.75 else 0.0)
            x[i,t:min(T,t+length),6]=a
            x[i,t:min(T,t+length),7]=b
            t+=length
        else:
            t+=1
np.save('/work/test_inputs.npy',x)
np.save('/work/test_first5.npy',x[:5])
print('saved candidate and',x.shape,'test inputs')
