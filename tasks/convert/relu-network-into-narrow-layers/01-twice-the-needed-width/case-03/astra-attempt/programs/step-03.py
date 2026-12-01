# WHY: Write weights from the stated absolute-value/ReLU identity, rank-7 factorization,
# paired-Snake identity, and whole-box scaling bounds. No network is evaluated.
import numpy as np
from itertools import product
S=np.load("/work/source_arrays.npz")
D=np.load("/work/algebra.npz")
W1,sw2,W3,svout = [S[k] for k in ["src_W1","src_W2","src_W3","src_V"]]
sb1,sb2,sb3,sc = [S[k] for k in ["src_b1","src_b2","src_b3","src_c"]]
lo,hi=S["box_lo"],S["box_hi"]
R,T=D["R"],D["T"]
def power_scale(m,limit):
    m=np.maximum(np.asarray(m,dtype=np.float64),np.finfo(np.float64).tiny)
    return np.exp2(np.floor(np.log2(limit/m)))
s1=power_scale(np.maximum(abs(D["z1_lo"]),abs(D["z1_hi"])),.5)
sx=power_scale((hi-lo)/2,.25)
bx=.5-sx*(lo+hi)/2
A1=np.zeros((22,5)); b1=np.zeros(22)
A1[:14]=s1[:,None]*W1; b1[:14]=s1*sb1
A1[14:19]=np.diag(sx); b1[14:19]=bx

# h1 = H1 @ g1 + d1 on the entire box.
H1=np.zeros((14,22))
H1[:,:14]=np.diag(.5/s1)
H1[:,14:19]=.5*W1/sx[None,:]
d1=.5*sb1-H1[:,14:19]@bx

# Seven scaled coordinates v = diag(sv) R h1, each bounded by 1/4.
sv=power_scale(np.maximum(abs(D["v_lo"]),abs(D["v_hi"])),.25)
C=sv[:,None]*(R@H1); d=sv*(R@d1)
A2=np.vstack((C,-C)); b2=np.r_[d,-d]
J=np.hstack((.5*np.eye(7),-.5*np.eye(7)))
A3=np.vstack((J,-J)); b3=np.zeros(14)

# J @ g3 = v by two applications of Snake(t)-Snake(-t)=2t.
Ts=T/sv[None,:]
Q=Ts@J
s2=power_scale(np.maximum(abs(D["z2_lo"]),abs(D["z2_hi"])),.5)
A4=np.zeros((20,14)); b4=np.zeros(20)
A4[:13]=s2[:,None]*Q; b4[:13]=s2*sb2
A4[13:]=J; b4[13:]=.5

# h2 = H2 @ g4 + d2, hence the third source preactivation is Z @ g4 + zb.
H2=np.zeros((13,20))
H2[:,:13]=np.diag(.5/s2)
H2[:,13:]=.5*Ts
d2=.5*sb2-.25*Ts@np.ones(7)
Z=W3@H2; zb=W3@d2+sb3
shift=np.exp2(np.ceil(np.log2(np.maximum(1.,1.-D["q_lo"]))))
A5=np.zeros((14,20)); b5=np.zeros(14)
A5[:10]=Z; b5[:10]=zb
A5[10:12]=.5*svout@Z
b5[10:12]=.5*svout@zb+shift
V=np.zeros((2,14))
V[:,:10]=.5*svout; V[:,10:12]=np.eye(2)
c=sc-shift
answer={name:np.asarray(value,dtype=np.float64) for name,value in
        dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
             A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c).items()}
assert all(np.all(np.isfinite(a)) and np.max(abs(a))<=1e15 for a in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/design.npz",H1=H1,d1=d1,sv=sv,J=J,H2=H2,d2=d2,Z=Z,zb=zb,
         s1=s1,sx=sx,bx=bx,s2=s2,shift=shift)
print("First triangle absolute arguments bounded by:", np.max(s1*np.maximum(abs(D["z1_lo"]),abs(D["z1_hi"]))))
print("Snake coordinate absolute bounds:", sv*np.maximum(abs(D["v_lo"]),abs(D["v_hi"])))
print("Fourth-layer triangle absolute arguments bounded by:", np.max(s2*np.maximum(abs(D["z2_lo"]),abs(D["z2_hi"]))))
print("Final shifted-channel lower bounds:",D["q_lo"]+shift)
print("Largest submitted coefficient:",max(np.max(abs(a)) for a in answer.values()))

# Generate inputs only; evaluation will occur exclusively through EXECUTE.
corners=np.array(list(product(*zip(lo,hi))),dtype=np.float64)
for i in range(4):
    np.save(f"/work/corners_{i}.npy",corners[8*i:8*(i+1)])
rng=np.random.default_rng(823417)
np.save("/work/random_8.npy",rng.uniform(lo,hi,size=(8,5)))
print("Wrote /work/answer.npz and five batches of test inputs.")
