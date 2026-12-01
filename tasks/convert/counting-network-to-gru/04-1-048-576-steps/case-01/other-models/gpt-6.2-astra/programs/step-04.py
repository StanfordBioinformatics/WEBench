# WHY: Construct the GRU analytically from the normalized rows and save it, checking the output-column identities used in the signed representation.
import numpy as np
a=np.load('/work/norm.npz')
w,u,b,v,c=[a[k] for k in ('w','u','b','v','c')]
H=48
R,Z,N=0,H,2*H
K=128.
B=64.
alpha=2.**-12   # per digit level
eps=2.**-16     # signed analogue representation
wi=np.zeros((3*H,3))
wh=np.zeros((3*H,H))
bi=np.zeros(3*H)
bh=np.zeros(3*H)
vo=np.zeros((4,H))
bi[R:R+H]=K
bi[Z:Z+H]=-K

auto=np.flatnonzero(u[:,0])
assert len(auto)==16
# ReLU forms whose values on the automaton are bits: threshold the preactivation at 1/2.
for j in list(auto)+[20,21]:
    wi[R+j]=K*u[j]
    wh[R+j]=K*w[j]
    bi[R+j]=K*(b[j]-.5)
    bh[N+j]=B
vo[:,auto]=v[:,auto]

# Represent the post-carry remainder as low + L * high in a mod-(L*M) counter.
# drive is a list of unit bits whose sum is the incoming event.
def counter(lo,hi,p,L,M,drive):
    for j,radix in ((lo,L),(hi,M)):
        # Increment on update, except reset exactly to zero when already at radix-1.
        bi[R+j]=K*(radix-1.5)
        wh[R+j,j]=-K/alpha
        bh[N+j]=alpha
        wh[N+j,j]=1.
    # Keep low unless driven; keep high unless driven with low maximal.
    bi[Z+lo]=K*.5
    wh[Z+lo,drive]=-K
    bi[Z+hi]=K*(L-.5)
    wh[Z+hi,lo]=-K/alpha
    wh[Z+hi,drive]=-K
    # The outgoing bit is set on the update that wraps both digits.
    bi[R+p]=-K*(L+M-1.5)
    wh[R+p,[lo,hi]]=K/alpha
    wh[R+p,drive]=K
    bh[N+p]=B
    vo[:,p]=v[:,p]

counter(32,15,1,5,11,auto[w[32,auto]==1])
counter(30,33,47,16,11,[1])

# Signed delay replacing the two ReLU half-wave lines.
line=[9,37,44,3,10,27]
wi[N+line[0],2]=eps
for prev,j in zip(line,line[1:]):
    wh[N+j,prev]=1.
# The automaton-gated final tap.
wh[R+13,auto]=K*w[13,auto]
bi[R+13]=-.5*K
wh[N+13,27]=1.
# The three merged signed sample-and-hold registers.
for j,load,data in [(5,20,9),(14,1,10),(19,47,9)]:
    bi[Z+j]=.5*K
    wh[Z+j,load]=-K
    wh[N+j,data]=1.

groups=[(27,[27],[0]),(13,[13],[2]),(5,[5,36],[28,42]),
        (14,[14,15],[26,33]),(19,[19,43],[24,41])]
accounted=set(auto)|{1,47}
for j,pos,neg in groups:
    assert all(np.array_equal(v[:,i],v[:,j]) for i in pos)
    assert all(np.array_equal(v[:,i],-v[:,j]) for i in neg)
    vo[:,j]=v[:,j]/eps
    accounted.update(pos+neg)
assert set(np.flatnonzero(np.any(v!=0,axis=0))).issubset(accounted)
weights=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=vo,c=c)
print("max magnitudes:", {k:np.max(np.abs(t)).item() for k,t in weights.items()})
np.savez('/work/answer.npz',**weights)
