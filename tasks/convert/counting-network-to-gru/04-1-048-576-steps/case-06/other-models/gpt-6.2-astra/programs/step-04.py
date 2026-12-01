# WHY: Construct the GRU analytically from the normalized source recurrences, without fitting.
import numpy as np
s=np.load('/work/scales.npy')
A=W['W']*s[None,:]/s[:,None]
B=W['U']/s[:,None]
d=W['b']/s
C=W['V']*s[None,:]
H=45
I=np.zeros((3*H,3))
R=np.zeros((3*H,H))
bi=np.zeros(3*H)
bh=np.zeros(3*H)
out=np.zeros((4,H))
K=2048.0  # sigmoid threshold gain, for half-integer margins
N=64.0    # tanh(N) rounds to 1
n=2*H
bi[:H]=K      # default reset gate: pass recurrent term
bi[H:n]=-K    # default update gate: overwrite
basis=np.eye(H+1)
one=basis[-1]
def gate(base,j,aff,input_coeffs=None):
    R[base+j]=aff[:H]
    bi[base+j]=aff[-1]
    if input_coeffs is not None:
        I[base+j]=input_coeffs

auto=[1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
ix={a:i for i,a in enumerate(auto+[12,21])}
# Each automaton ReLU preactivation is integral and at most one on its reachable domain.
for a in auto:
    j=ix[a]
    pre=d[a]*one+sum(A[a,l]*basis[ix[l]] for l in np.flatnonzero(A[a]))
    gate(0,j,K*(pre-.5*one),K*B[a])
    bh[n+j]=N             # n is tanh(N*r)
    out[:,j]=C[:,a]
# Started flag and first-step pulse
bi[n+ix[12]]=N
bi[n+ix[21]]=N
R[n+ix[21],ix[12]]=-N

def make_counter(bits,pulse,M,event):
    # Logical bits represent 2^k-M + count; physical bits XOR off the initial offset.
    k=len(bits)
    offset=(1<<k)-M
    ob=[(offset>>i)&1 for i in range(k)]
    logical=[(one-basis[j] if o else basis[j]) for j,o in zip(bits,ob)]
    missing=[one-l for l in logical]
    miss_carry=one-event
    for i,j in enumerate(bits):
        if ob[i]:
            # Toggle only on carry AND some missing bit at this or a higher position.
            test=sum(missing[i:])-(k+1)*miss_carry-.5*one
        else:
            test=.5*one-miss_carry
        gate(H,j,-K*test) # z=0 toggles, z=1 holds
        bi[n+j]=N
        R[n+j,j]=-N       # tanh(N*(1-bit)) complements a binary bit
        miss_carry=miss_carry+missing[i]
    gate(0,pulse,K*(.5*one-miss_carry))
    bh[n+pulse]=N

f1,f2=25,33
event=sum(A[41,a]*basis[ix[a]] for a in auto)
make_counter(list(range(18,25)),f1,85,event)
make_counter(list(range(26,33)),f2,109,basis[f1])
out[:,f1]=C[:,32]
out[:,f2]=C[:,8]

# Signed delay stages: current, one-step, two-step, and gated three-step.
alpha=2.0**-16
D0,D1,D2,Dg,L0,L1,L2=range(34,41)
I[n+D0,2]=alpha
R[n+D1,D0]=R[n+D2,D1]=R[n+Dg,D2]=1.
read_enable=sum(A[4,a]*basis[ix[a]] for a in auto)
gate(0,Dg,K*(read_enable-.5*one))
out[:,D2]=C[:,3]/alpha
out[:,Dg]=C[:,4]/alpha
# A positive/negative sample pair plus its retained pair contributes one signed hold.
for j,src,enable,readrow in [(L0,D0,ix[21],28),(L1,D1,f1,25),(L2,D1,f2,30)]:
    R[n+j,src]=1.
    gate(H,j,K*(.5*one-basis[enable]))
    out[:,j]=C[:,readrow]/alpha

ans=dict(W_ih=I,W_hh=R,b_ih=bi,b_hh=bh,V=out,c=W['c'].copy())
for name,arr in ans.items():
    print(name,arr.shape,arr.dtype,'max magnitude',np.abs(arr).max())
np.savez('/work/answer.npz',**ans)
