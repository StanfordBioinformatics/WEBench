# WHY: Construct the stated 72-unit collocation GRU entirely from source
# weights, and generate public-law inputs solely for EXECUTE validation.
import numpy as np
S=np.load('/work/sources.npz')
D=np.load('/work/linear_parts.npz')
R=np.load('/work/reduction.npz')
T=R['T']; sel=R['sel']
H=72
out={'W_ih':np.zeros((3*H,8)), 'W_hh':np.zeros((3*H,H)),
     'b_ih':np.zeros(3*H), 'b_hh':np.zeros(3*H),
     'V':np.zeros((8,H)), 'c':np.r_[S['A_c'],S['B_c']]}
for j,n in enumerate(['A','B']):
    core=D[n+'_core']; aux=D[n+'_aux']; Tc=T[49*j:49*(j+1)]
    ci=np.arange(15*j,15*(j+1))
    for g in range(3):
        srcrows=g*64+core; dstrows=g*H+ci
        out['W_ih'][dstrows]=S[n+'_W_ih'][srcrows]
        out['W_hh'][np.ix_(dstrows,ci)]=S[n+'_W_hh'][np.ix_(srcrows,core)]
        out['W_hh'][np.ix_(dstrows,np.arange(30,72))]=S[n+'_W_hh'][np.ix_(srcrows,aux)]@Tc
        out['b_ih'][dstrows]=S[n+'_b_ih'][srcrows]
        out['b_hh'][dstrows]=S[n+'_b_hh'][srcrows]
    oo=np.arange(4*j,4*(j+1))
    out['V'][np.ix_(oo,ci)]=S[n+'_V'][:,core]
    out['V'][np.ix_(oo,np.arange(30,72))]=S[n+'_V'][:,aux]@Tc
for k,row in enumerate(sel):
    j=int(row//49); n=['A','B'][j]
    aux=D[n+'_aux']; unit=int(aux[row%49]); Tc=T[49*j:49*(j+1)]
    for g in range(3):
        sr=g*64+unit; dr=g*H+30+k
        out['W_ih'][dr]=S[n+'_W_ih'][sr]
        out['W_hh'][dr,30:]=S[n+'_W_hh'][sr,aux]@Tc
        out['b_ih'][dr]=S[n+'_b_ih'][sr]
        out['b_hh'][dr]=S[n+'_b_hh'][sr]
np.savez('/work/answer.npz',**out)
print('parameter count',sum(x.size for x in out.values()),'max magnitude',max(np.abs(x).max() for x in out.values()))

rng=np.random.default_rng(20260921)
X=np.zeros((64,256,8),dtype=np.float64)
for s in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=int(rng.integers(-64,65))
            X[s,t:min(t+length,256),ch]=value/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[s,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            value=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            partner=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[s,t:min(t+length,256),6]=value
            X[s,t:min(t+length,256),7]=partner*value
            t+=length
        else:
            t+=1
np.save('/work/validation_inputs.npy',X)
for i in range(16):
    np.save(f'/work/validation_{i:02d}.npy',X[4*i:4*i+4])
