# WHY: Refine the weight metric to penalize opposing-filter cancellation, then rebuild c1-c3.
from pathlib import Path
p=Path("/work/weight_algebra.py")
p.write_text(p.read_text()+r'''

def geometry_features(A,linear=1.,quadratic=.5,norm=.25):
    # Gram matrix of: linear weight rows, normalized row outer-products, and row norms.
    G=A@A.T
    n=np.sqrt(np.maximum(np.diag(G),1e-20))
    H=linear*G+quadratic*(G*G)/(n[:,None]*n[None,:])+norm*n[:,None]*n[None,:]
    return sqrt_psd(H)
''')

Path("/work/build_backbone.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from weight_algebra import *
W=np.load("/work/source_weights.npz")
S=np.load("/work/folding_scales.npz")
classes=W["subset"].astype(int)
O=W["fc2_w"][classes].copy()
O-=O.mean(0,keepdims=True)
importance={}
imp=np.sum(O*O,axis=0)
imp=np.sum(imp[:,None]*W["fc1_w"]**2,axis=0)
for i in range(6,0,-1):
    importance[i]=imp
    K=full4(W,True) if i==4 else W[f"conv{i}_w"]
    imp=np.einsum("o,oiyx->i",imp,K*K)
    imp/=np.mean(imp)
def shrink_axis(K,axis,newsize):
    old=K.shape[axis]
    if old==newsize:return K.copy()
    R=np.zeros((old,newsize))
    for j,t in enumerate(np.linspace(0,newsize-1,old)):
        lo=int(np.floor(t));hi=min(lo+1,newsize-1)
        R[j,lo]+=1-(t-lo);R[j,hi]+=t-lo
    return np.moveaxis(np.tensordot(K,R,axes=([axis],[0])),-1,axis)
D=np.eye(3);mprev=S["m0"];Cprev=S["C0"];rho=S["rho0"]
ans={};extra={}
for i,k,n in [(1,16,64),(2,32,32),(3,48,16)]:
    K=np.einsum("oiyx,ij->ojyx",W[f"conv{i}_w"],D,optimize=True)
    K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)
    gain=np.clip(S[f"sigma{i}"]/np.sqrt(np.maximum(np.diag(V),1e-12)),.55,2.5)
    K*=gain[:,None,None,None]
    V=gram(K,Cprev,rho)
    mu=S[f"mu{i}"]; b=mu-avgkernel(K,n,2)@mprev
    raw=features(K,Cprev,rho,.3*mu)
    A=geometry_features(raw)
    ip=np.sqrt(importance[i]/np.mean(importance[i]))
    sel,D,err=nonnegative_dictionary(A,k,ip)
    ans[f"c{i}_w"]=K[sel];ans[f"c{i}_b"]=b[sel]
    m,Cout,p=relu_mom(mu,V)
    Cprev=Cout[np.ix_(sel,sel)];mprev=m[sel];rho=S[f"rho{i}"]
    extra[f"selected{i}"]=sel;extra[f"decoder{i}"]=D
    extra[f"mean{i}"]=mprev;extra[f"cov{i}"]=Cprev
    extra[f"all_mean{i}"]=m;extra[f"gain{i}"]=gain
    rawerr=np.sum(ip[:,None]*(raw-D@raw[sel])**2)/np.sum(ip[:,None]*raw**2)
    print("block",i,"selected",sel.tolist(),"geometry error",round(err,4),
          "linear tensor error",round(float(rawerr),4),
          "gain",np.round([gain.min(),gain.mean(),gain.max()],3),
          "decoder sums",np.round([D.sum(1).min(),D.sum(1).mean(),D.sum(1).max()],3))
np.savez("/work/backbone.npz",**ans)
np.savez("/work/backbone_algebra.npz",**extra,**{f"importance{i}":importance[i] for i in importance})
''')
exec(Path("/work/build_backbone.py").read_text())
