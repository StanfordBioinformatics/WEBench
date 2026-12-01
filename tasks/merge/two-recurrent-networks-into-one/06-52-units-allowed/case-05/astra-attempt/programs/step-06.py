# WHY: Construct the merged GRU by an algebraic shared-subspace transformation; generate independent validation inputs.
import numpy as np
S=np.load('/work/sources.npz'); D=np.load('/work/linear_parts.npz'); J=np.load('/work/joint_linear.npz')
H=52; q=15; scale=0.001
U=J['U'][:,:q]
Fr=U.T@J['F']@U; Gr=U.T@J['G']; dr=U.T@J['d']
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
I[2,:q]=scale*Gr
R[2,:q,:q]=2*Fr
bi[1,:q]=-40
bi[2,:q]=scale*dr
offset=q; lo=0
for j,p in enumerate(['A','B']):
    lin=D[p+'_lin']; non=D[p+'_non']
    m=len(non); L=len(lin); Up=U[lo:lo+L]
    si=S[p+'_W_ih'].reshape(3,64,8); sr=S[p+'_W_hh'].reshape(3,64,64)
    I[:,offset:offset+m]=si[:,non]
    R[:,offset:offset+m,:q]=sr[:,non][:,:,lin]@Up/scale
    R[:,offset:offset+m,offset:offset+m]=sr[:,non][:,:,non]
    bi[:,offset:offset+m]=S[p+'_b_ih'].reshape(3,64)[:,non]
    bh[:,offset:offset+m]=S[p+'_b_hh'].reshape(3,64)[:,non]
    V[4*j:4*j+4,:q]=S[p+'_V'][:,lin]@Up/scale
    V[4*j:4*j+4,offset:offset+m]=S[p+'_V'][:,non]
    offset+=m; lo+=L
out=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[S['A_c'],S['B_c']])
np.savez('/work/answer.npz',**out)
print('active units',offset,'max parameter magnitude',max(np.max(np.abs(v)) for v in out.values()))
rng=np.random.default_rng(410927)
def make_inputs(n):
    X=np.zeros((n,256,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<256:
                length=int(rng.integers(8,49)); val=int(rng.integers(-64,65))
                X[i,t:min(t+length,256),ch]=val/64
                t+=length
        for ch in range(3,6):
            amp=int(rng.integers(16,65))
            X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
        t=0
        while t<256:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
                mode=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
                X[i,t:min(t+length,256),6]=amp
                X[i,t:min(t+length,256),7]=mode*amp
                t+=length
            else: t+=1
    return X
X=make_inputs(80)
np.save('/work/validation_all.npy',X)
np.save('/work/validation_first5.npy',X[:5])
print('validation inputs saved',X.shape)
