# WHY: Construct the target by algebraic ReLU-to-absolute-value identities,
# bounded triangle-wave identity branches, and small-angle sine identities.
# All bounds concern the full box; no network is run here.
import numpy as np
D = np.load("/work/source_weights.npz")
R = np.load("/work/reduction.npz")
lo, hi = D["box_lo"], D["box_hi"]
Q,q,U,T,t = [R[k] for k in ["Q","q","U","T","t"]]
W3,b3src = D["src_W3"],D["src_b3"]
l2,u2 = R["lower"],R["upper"]

# Whole-box third-layer interval bounds.
h2lo,h2hi = np.maximum(l2,0),np.maximum(u2,0)
p3lo = np.maximum(W3,0)@h2lo + np.minimum(W3,0)@h2hi+b3src
p3hi = np.maximum(W3,0)@h2hi + np.minimum(W3,0)@h2lo+b3src
print("Third-layer preactivation interval bounds:")
print(np.column_stack([p3lo,p3hi]))
assert p3lo[0] > 0 and p3hi[2] < 0

# g2 = (five absolute forms, five shifted coordinates, two zeros).
M = np.zeros((15,12))
M[:,:5],M[:,5:10] = U,T
d = t+T@(lo-1)
canonical = np.array([1,2,3,4,8,10,12,14])
E,F,f = np.zeros((15,8)),np.zeros((15,12)),np.zeros(15)
assigned = set()
for k,j in enumerate(canonical):
    E[j,k] = .5
    F[j],f[j] = .5*M[j],.5*d[j]
    assigned.add(int(j))
for j,parent,scale in [(11,1,-1.),(5,2,-.5),(13,12,-.5)]:
    k = int(np.flatnonzero(canonical==parent)[0])
    assert np.array_equal(M[j],scale*M[parent]) and d[j]==scale*d[parent]
    E[j,k] = abs(scale)/2
    F[j],f[j] = .5*M[j],.5*d[j]
    assigned.add(j)
for j in [0,7,9]:
    assert l2[j] > 0
    F[j],f[j] = M[j],d[j]
    assigned.add(j)
assert u2[6] < 0
assigned.add(6)
assert assigned==set(range(15))
C,B,e = W3@E,W3@F,W3@f+b3src
assert np.array_equal(C[4],-C[1])
assert np.array_equal(B[4],-B[1])
assert e[4]==-e[1]
keep = [0,1,3]
C,B,e = C[keep],B[keep],e[keep]
print("Coefficients on eight second-layer absolute features:\n",C)
print("Remaining linear coefficients:\n",B)
print("Remaining constants:",e)

# Bounds for the affine channels passed through triangle wave.
formlo = np.maximum(Q,0)@lo + np.minimum(Q,0)@hi+q
formhi = np.maximum(Q,0)@hi + np.minimum(Q,0)@lo+q
g2lo,g2hi = np.zeros(12),np.zeros(12)
g2hi[:5] = np.maximum(abs(formlo),abs(formhi))
g2lo[5:10],g2hi[5:10] = 1,hi-lo+1
rlo = np.maximum(B,0)@g2lo + np.minimum(B,0)@g2hi+e
rhi = np.maximum(B,0)@g2hi + np.minimum(B,0)@g2lo+e
shift = np.maximum(0,np.ceil(-rlo)+1)
rho = np.exp2(-np.ceil(np.log2(2*(rhi+shift+1))))
absmax = np.maximum(abs(l2[canonical]),abs(u2[canonical]))
tau = np.exp2(-np.ceil(np.log2(2*(absmax+1))))
print("Triangle absolute-channel maximum |z|:",tau*absmax)
print("Triangle affine-channel z bounds:\n",
      np.column_stack([rho*(rlo+shift),rho*(rhi+shift)]))
assert np.all(rho*(rlo+shift)>0)
assert np.all(rho*(rhi+shift)<.5)
assert np.all(tau*absmax<.5)

eps1=eps4=2.**-40
mid=(lo+hi)/2
A1,b1 = np.zeros((8,5)),np.zeros(8)
A1[:5] = eps1*np.eye(5)
b1[:5] = -eps1*mid
A2,b2 = np.zeros((12,8)),np.zeros(12)
A2[:5,:5],b2[:5] = Q/eps1,Q@mid+q
A2[5:10,:5],b2[5:10] = np.eye(5)/eps1,mid-lo+1
A3,b3 = np.zeros((14,12)),np.zeros(14)
A3[:8],b3[:8] = tau[:,None]*M[canonical],tau*d[canonical]
A3[8:11],b3[8:11] = rho[:,None]*B,rho*(e+shift)
A4,b4 = np.zeros((5,14)),np.zeros(5)
A4[:3,:8] = eps4*C/tau[None,:]
for j in range(3):
    A4[j,8+j] = eps4/rho[j]
    b4[j] = -eps4*shift[j]
V,c = np.zeros((6,5)),np.array([50.,50.,-100.,273.,273.,-546.])
V[:3,1] = np.array([4.,-8.,4.])/eps4
V[3:,0] = np.array([-2.,-2.,4.])/eps4
V[3:,2] = np.array([0.,2.,-2.])/eps4

# Head slack: first output's third branch is 150 below its first branch.
# Second output's third branch is below a desired branch throughout the box.
branch0_lower = 273-2*p3hi[0]
slackbranch_upper = 4*p3hi[0]-2*p3lo[3]-546
print("Second-output desired branch lower bound:",branch0_lower)
print("Second-output extra branch upper bound:",slackbranch_upper)
assert slackbranch_upper < branch0_lower
assert np.array_equal(V[:3].sum(axis=0),np.zeros(5))
assert np.array_equal(V[3:].sum(axis=0),np.zeros(5))

answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(abs(a))<=1e15
np.savez("/work/answer.npz",**answer)
np.savez("/work/design.npz",M=M,d=d,canonical=canonical,C=C,B=B,e=e,
         shift=shift,rho=rho,tau=tau,p3lo=p3lo,p3hi=p3hi,
         eps1=eps1,eps4=eps4)
print("Wrote /work/answer.npz; largest weight:",
      max(np.max(abs(a)) for a in answer.values()))
print("Input sine argument bound:",eps1*np.max((hi-lo)/2))
print("Final sine argument ideal bound:",
      eps4*np.max(np.maximum(abs(p3lo[keep]),abs(p3hi[keep]))))
