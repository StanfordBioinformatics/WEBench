# WHY: Build the chosen 44-unit GRU by an explicit analytical transformation: 12 shared near-linear units plus both exact nonlinear cores.
import numpy as np
S=np.load("/work/shared16.npz"); Q=np.load("/work/reduction12.npz")
D=np.load("/work/linear_parts.npz"); W0=np.load("/work/sources.npz")
T,J=Q["T"],Q["J"]; a=J@S["F"]@T; g=J@S["G"]; b=J@S["d"]
# Domain-wide linear state bound from matrix impulse norms, not evaluation on any input.
power=np.eye(12); bound=np.zeros(12)
for _ in range(2048):
    bound += np.sum(np.abs(power@g),axis=1)+np.abs(power@b)
    power=power@a
scale=1e-4/max(bound)
print("domain linear-state bound",bound,"scale",scale,"remaining power norm",np.linalg.norm(power))
H=44
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
# r=z=1/2 for the shared block. Its linearized recurrence is scale*(a q+g x+b).
I[2,:12]=2*scale*g
R[2,:12,:12]=4*(a-.5*np.eye(12))
bi[2,:12]=2*scale*b
for p,off,coff,yoff in [("A",0,12,0),("B",48,28,4)]:
    K,L=D[p+"_K"],D[p+"_L"]
    E=S["U"][off:off+48]@T/scale
    Wi=W0[p+"_W_ih"].reshape(3,64,8)
    Wh=W0[p+"_W_hh"].reshape(3,64,64)
    b0=W0[p+"_b_ih"].reshape(3,64); b1=W0[p+"_b_hh"].reshape(3,64)
    ids=np.arange(coff,coff+16)
    for gate in range(3):
        I[gate,ids]=Wi[gate,K]
        bi[gate,ids]=b0[gate,K]; bh[gate,ids]=b1[gate,K]
        R[gate][np.ix_(ids,ids)]=Wh[gate][np.ix_(K,K)]
        R[gate,ids,:12]=Wh[gate][np.ix_(K,L)]@E
    V[yoff:yoff+4,:12]=W0[p+"_V"][:,L]@E
    V[yoff:yoff+4,ids]=W0[p+"_V"][:,K]
answer=dict(W_ih=I.reshape(132,8),W_hh=R.reshape(132,44),
            b_ih=bi.reshape(132),b_hh=bh.reshape(132),V=V,
            c=np.r_[W0["A_c"],W0["B_c"]])
np.savez("/work/answer.npz",**answer)
np.savez("/work/construction.npz",a=a,g=g,b=b,scale=scale,T=T,J=J)
print("parameter count",sum(v.size for v in answer.values()))
print("maximum parameter",max(np.max(np.abs(v)) for v in answer.values()))
