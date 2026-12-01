# WHY: Assemble the 44-unit GRU by a weight-derived balanced projection of the joint linear part and by copying both nonlinear heads.
import sys
sys.path.insert(0,'/work')
from structred import *
a,b,U,D,N=struct(W)
X=domain_gram(D,N)
off=la.solve(np.eye(15)-D,N[:,-1])
XX=np.outer(off,off)
Y=X+XX+dlyap(D,XX)/256
# Incoming gate perturbations do not affect the readout as directly as current state perturbations.
# Include every gate connection; scale by gate type and outgoing readout norms of the affected units.
Cs=[]
for p,u in [(a,U[:len(a['lin'])]),(b,U[len(a['lin']):])]:
    lin,dyn=p['lin'],p['dyn']
    g=la.norm(p['V'][:,dyn],axis=0)
    g=(g+np.median(g))/2
    Hdl=p['H'][:,dyn][:,:,lin]@u
    Cg=(Hdl*(np.array([.15,.25,.4])[:,None]*g)[:,:,None]).reshape(-1,15)
    Cs.extend((p['V'][:,lin]@u,Cg))
C=np.vstack(Cs)
O=dlyap(D.T,C.T@C)
S=sqrtpsd(Y)
e,v=la.eigh(sym(S.T@O@S))
v=v[:,::-1][:,:14]
K=S@v; L=la.solve(S.T,v).T
print('balanced importance',np.sqrt(e[::-1]))
print('left/right inverse err',la.norm(L@K-np.eye(14)),'reduced spectral radius',np.max(np.abs(la.eigvals(L@D@K))))
# Red state's scale is 1e-4 relative to these reduced coordinates. With z=r=.5:
# hnew ~= .5*h + .5*(W_in*x + b_in + .5*W_hn*h).
sz=1e-4
Wih=np.zeros((3,44,8));Whh=np.zeros((3,44,44))
Bi=np.zeros((3,44));Bh=np.zeros((3,44));V=np.zeros((8,44))
Wih[2,:14]=2*sz*L@N[:,:8]
Bi[2,:14]=2*sz*L@N[:,8]
Whh[2,:14,:14]=4*(L@D@K-.5*np.eye(14))
i0=14
for idx,(p,u) in enumerate([(a,U[:len(a['lin'])]),(b,U[len(a['lin']):])]):
    lin,dyn=p['lin'],p['dyn']
    sl=slice(i0,i0+len(dyn))
    Wih[:,sl]=p['I'][:,dyn]
    Whh[:,sl,sl]=p['H'][:,dyn][:,:,dyn]
    Whh[:,sl,:14]=p['H'][:,dyn][:,:,lin]@u@K/sz
    Bi[:,sl]=p['bi'][:,dyn]; Bh[:,sl]=p['bh'][:,dyn]
    os=slice(4*idx,4*idx+4)
    V[os,:14]=p['V'][:,lin]@u@K/sz
    V[os,sl]=p['V'][:,dyn]
    i0+=len(dyn)
assert i0==44
dout=dict(W_ih=Wih.reshape(132,8),W_hh=Whh.reshape(132,44),b_ih=Bi.ravel(),b_hh=Bh.ravel(),V=V,c=np.r_[a['c'],b['c']])
print('maxabs',max(np.max(np.abs(t)) for t in dout.values()))
np.savez('/work/answer.npz',**dout)
