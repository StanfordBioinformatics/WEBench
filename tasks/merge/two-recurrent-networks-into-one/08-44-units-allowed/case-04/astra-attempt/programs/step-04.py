# WHY: Construct a 44-unit GRU by balanced truncation of weight-derived linear operators, preserving all nonlinear units; generate test inputs without running networks.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from pathlib import Path
S=np.load("/work/sources.npz")
L=np.load("/work/linear_analysis.npz")
F,G,D=L["F"],L["G"],L["D"]
K=G.copy(); blocks=[]
for i in range(24):
    blocks.append(K); K=F@K
U,sv,_=np.linalg.svd(np.concatenate(blocks,axis=1),full_matrices=False)
U=U[:,:15]
f=U.T@F@U; g=U.T@G; d=D@U
P=solve_discrete_lyapunov(f,g@g.T)
Q=solve_discrete_lyapunov(f.T,d.T@d)
R=np.linalg.cholesky((P+P.T)/2)
O=np.linalg.cholesky((Q+Q.T)/2)
ub,s,vh=np.linalg.svd(O.T@R)
T=R@vh.T/np.sqrt(s)[None,:]
Ti=(ub.T@O.T)/np.sqrt(s)[:,None]
q=13
lift=U@T[:,:q]
project=Ti[:q]@U.T
fr=project@F@lift; gr=project@G
print("retained HSV",s[:q],"discarded",s[q:])
print("invariance residual",np.linalg.norm(F@U-U@f), "input residual",np.linalg.norm(G-U@g))
print("biorthogonality residual",np.linalg.norm(project@lift-np.eye(q)))
print("reduced spectral radius",max(abs(np.linalg.eigvals(fr))))
H=44; scale=1e-4
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.concatenate([S["A_c"],S["B_c"]])}
out["b_ih"][:q]=40.
out["b_ih"][H:H+q]=-40.
out["W_ih"][2*H:2*H+q]=scale*gr[:,:8]
out["b_ih"][2*H:2*H+q]=scale*gr[:,8]
out["W_hh"][2*H:2*H+q,:q]=fr
pos=q; lo=0
for j,p in enumerate(("A","B")):
    n,l=L[p+"_N"],L[p+"_L"]
    ids=np.arange(pos,pos+len(n))
    li=lift[lo:lo+len(l)]/scale
    for gate in range(3):
        rows=gate*H+ids
        sr=gate*64+n
        out["W_ih"][rows]=S[p+"_W_ih"][sr]
        out["b_ih"][rows]=S[p+"_b_ih"][sr]
        out["b_hh"][rows]=S[p+"_b_hh"][sr]
        out["W_hh"][np.ix_(rows,ids)]=S[p+"_W_hh"][np.ix_(sr,n)]
        out["W_hh"][rows,:q]=S[p+"_W_hh"][np.ix_(sr,l)]@li
    out["V"][4*j:4*j+4,:q]=S[p+"_V"][:,l]@li
    out["V"][np.ix_(np.arange(4*j,4*j+4),ids)]=S[p+"_V"][:,n]
    pos+=len(n); lo+=len(l)
assert pos==44
np.savez("/work/answer.npz",**out)
np.savez("/work/balanced13.npz",**out)
np.savez("/work/reduction.npz",U=U,f=f,g=g,d=d,T=T,Ti=Ti,lift=lift,project=project,fr=fr,gr=gr,s=s)
rng=np.random.default_rng(420317)
X=np.zeros((100,256,8))
pulse_vals=np.r_[np.arange(-64,-31),np.arange(32,65)]
for x in X:
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[t:min(256,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); a=rng.choice(pulse_vals)/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            x[t:min(256,t+length),6]=a
            x[t:min(256,t+length),7]=b
            t+=length
        else: t+=1
np.save("/work/test_inputs.npy",X)
np.save("/work/test5.npy",X[:5])
print("Candidate saved; max absolute weight",max(np.max(np.abs(v)) for v in out.values()))
