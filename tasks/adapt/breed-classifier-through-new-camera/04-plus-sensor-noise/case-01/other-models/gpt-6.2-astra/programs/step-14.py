# WHY: Inspect the centering vector encoded in folded conv2 biases by projection onto conv2's channel DC weights.
import sys
sys.path.insert(0,'/work')
from design import *
from inverse import setup,ip
mu,S,bl,m=setup(W)
w=W['conv1_w'].reshape(32,45)
nr=np.sqrt(ip(w,m['SS'],w))
prob=lambda r,n: np.mean((2*np.arange(n//2)[:,None]+r>=0)&(2*np.arange(n//2)[:,None]+r<n),axis=0)
p1=prob(ry,64)*prob(rx,64)
beta=W['conv1_b']+np.einsum('icp,p,c->i',w.reshape(32,3,15),p1,mu)
p2=prob(np.arange(-2,3),32)[:,None]*prob(np.arange(-1,2),32)
dc=np.einsum('oiyx,yx->oi',W['conv2_w'],p2)
print("dc SVD extremes",np.linalg.svd(dc,compute_uv=False)[[0,-1]])
prior=(.355+.056*np.abs(aligns(W,bl)))*nr+beta*.5
i0=np.linalg.lstsq(dc,-W['conv2_b'],rcond=None)[0]
v=np.linalg.solve(dc.T@dc+.90*np.eye(32), .90*prior-dc.T@W['conv2_b'])
print("rms bias residual before and after",*[round(np.mean((dc@h+W['conv2_b'])**2)**.5,3) for h in (prior,v)])
print("index  DC-bias projections: raw, shrunk, shrunk relative to kernel norm after centering")
for i in range(32):
    print(i,*np.round([i0[i],v[i],(v[i]-.5*beta[i])/nr[i]],3))
