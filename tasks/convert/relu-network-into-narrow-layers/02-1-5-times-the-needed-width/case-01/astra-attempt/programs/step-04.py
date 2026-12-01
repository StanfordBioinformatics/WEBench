# WHY: Construct weights from the verified algebraic reduction and bound approximation error over the box.
import numpy as np
S=np.load("/work/supplied.npz")
D=np.load("/work/reduction.npz")
T,C,R=D["T"],D["C"],D["R"]
eps=2.0**-44
sigma=2.0**-44
scale=1.0/16.0
shifts=np.array([128.0,64.0])

# Six absolute affine features, followed by three positive affine carriers.
P=np.array([[1,2,1],[-1,0,1],[-1,0,1],[-1,-1,0],
            [1,2,0],[1,2,0],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float64)
pb=np.array([-2,.25,1,.5,.5,-3.5,1,3,2],dtype=np.float64)
A1=np.zeros((5,3)); A1[:3]=eps*np.eye(3)
b1=np.zeros(5)
A2=np.zeros((12,5)); A2[:9,:3]=(scale/eps)*P
b2=np.zeros(12); b2[:9]=scale*pb

# Decoder from [g2,1] to [|a|,|b|,|c|,|d|,|f|,|g|,x,y,z,1].
decode=np.zeros((10,13))
decode[:9,:9]=np.eye(9)/scale
decode[6:9,-1]=[-1,-3,-2]
decode[9,-1]=1
Q=np.vstack([T,R])@decode
Q[7:9,-1]+=shifts
A3=np.zeros((22,12)); A3[:9]=Q[:,:12]
b3=np.zeros(22); b3[:9]=Q[:,-1]; b3[11:20]=1
A4=sigma*np.eye(11); b4=np.zeros(11)
A5=np.eye(11); b5=np.zeros(11)
V=np.zeros((2,11)); V[:,:7]=C/sigma
V[0,7]=1/sigma; V[1,8]=1/sigma
c=-shifts
answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
            A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
for name,v in answer.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e15
np.savez("/work/answer.npz",**answer)

# Domain analysis only: interval bounds, not evaluations at particular inputs.
lo=S["box_lo"]-1e-9; hi=S["box_hi"]+1e-9
def interval(M,b,low,high):
    return (np.maximum(M,0)@low+np.minimum(M,0)@high+b,
            np.maximum(M,0)@high+np.minimum(M,0)@low+b)
pl,pu=interval(P,pb,lo,hi)
assert np.all(pl[6:9]>0)
assert np.max(np.maximum(abs(pl),abs(pu))*scale)<1
abslow=np.where((pl[:6]<=0)&(pu[:6]>=0),0,
                np.minimum(abs(pl[:6]),abs(pu[:6])))
absup=np.maximum(abs(pl[:6]),abs(pu[:6]))
fl=np.r_[abslow,lo]; fu=np.r_[absup,hi]
tl,tu=interval(T[:,:9],T[:,9],fl,fu)
rl,ru=interval(R[:,:9],R[:,9]+shifts,fl,fu)
assert np.all(rl>0)
tmax=np.maximum(abs(tl),abs(tu))
rmax=np.maximum(abs(rl),abs(ru))
input_error=eps*np.maximum(abs(S["box_lo"]),abs(S["box_hi"]))**2
feature_error=np.r_[abs(P[:6])@input_error,input_error,0.]
snake_error=abs(C)@(abs(T)@feature_error)+abs(R)@feature_error
softsign_error=sigma*(abs(C)@(tmax*tmax)+rmax*rmax)
print("Second-stage affine bounds:",list(zip(tl,tu)))
print("Shifted residual bounds:",list(zip(rl,ru)))
print("Real-arithmetic Snake error bound:",snake_error)
print("Real-arithmetic softsign error bound:",softsign_error)
print("Total analytic approximation bound:",snake_error+softsign_error)
print("Largest submitted magnitude:",max(abs(v).max() for v in answer.values()))
np.savez("/work/design_bounds.npz",snake_error=snake_error,
         softsign_error=softsign_error,eps=eps,sigma=sigma,shifts=shifts)
