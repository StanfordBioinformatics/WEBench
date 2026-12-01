# WHY: Refine the residual block by nonnegative factorization of weight tensors, with classifier-weight geometry in the loss.
from pathlib import Path
p=Path("/work/weight_design.py")
s=p.read_text()
insert=r'''
def contrast_shift(W,cin,length=1.5):
    o,c,h,w=W.shape
    phase=np.zeros((4,o,c,h+1,w+1))
    for k,(di,dj) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        phase[k,:,:,di:di+h,dj:dj+w]=W
    phase-=phase.mean(axis=0)
    p=np.array([(i,j) for i in range(h+1) for j in range(w+1)],float)
    C=spatial_cov(p,p,length)
    D=phase.reshape(4,o,c,-1)
    var=np.einsum("pocn,cd,nm,podm->o",D,cin,C,D,optimize=True)/4
    raw=np.sqrt(np.maximum(var,1e-12))
    # Relative contrast only: no estimated or observed activation values are fitted.
    return np.clip(0.55*np.sqrt(raw/np.median(raw)),0.25,1.0)
'''
s=s.replace("def project_pool_kernel",insert+"\ndef project_pool_kernel")
s=s.replace('W=project_pool_kernel(W,length=2.0 if l==1 else 1.5)\n        # Fixed, normalized-coordinate envelope shift for omitted max pooling.\n        b=b+0.55',
'''pool_shift=contrast_shift(W,cin,length=2.0 if l==1 else 1.5)
        W=project_pool_kernel(W,length=2.0 if l==1 else 1.5)
        b=b+pool_shift''')
p.write_text(s)
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_design import construct_backbone,symroot
D,M=construct_backbone()
W=M["full_W4"]; b=M["full_b4"]; A=M["A4"].copy(); sel=M["sel4"]
C=symroot(M["cin4"])
X=np.column_stack([W@C,0.35*(b+W.sum(axis=1)),0.25*np.ones(len(W))])
B0=X[sel].copy(); B=B0.copy()
imp=M["importance4"];imp=imp/np.mean(imp)
G=np.diag(imp**2)
F=M["F4"]
G+=0.5*np.trace(G)/(np.linalg.norm(F)**2)*(F.T@F)
norm=np.sqrt(np.sum(X*(G@X)))
def loss(A,B):
    E=X-A@B
    return np.sqrt(np.sum(E*(G@E)))/norm
print("refinement initial weighted kernel error",loss(A,B))
for it in range(50):
    H=A.T@G@A
    reg=.08*np.trace(H)/len(H)
    B=np.linalg.solve(H+reg*np.eye(len(H)),A.T@G@X+reg*B0)
    B[:,-1]=.25
    gram=B@B.T
    L=np.linalg.eigvalsh(G)[-1]*np.linalg.eigvalsh(gram)[-1]
    Y=A.copy(); t=1.
    for j in range(120):
        grad=G@(Y@B-X)@B.T
        N=np.maximum(0,Y-grad/L)
        tn=(1+np.sqrt(1+4*t*t))/2
        Y=N+(t-1)/tn*(N-A)
        A=N;t=tn
    if it in [0,9,24,49]:
        print("iteration",it+1,"weighted kernel error",loss(A,B),"A row sums",
              np.min(A.sum(1)),np.median(A.sum(1)),np.max(A.sum(1)))
wn=B[:,:48]@np.linalg.inv(C)
bn=B[:,48]/.35-wn.sum(axis=1)
D["c4_w"]=wn[:,:,None,None];D["c4_b"]=bn
M["A4"]=A
M["L"]=M["F4"]@A
M["lb"]=M["fb"]+M["F4"]@(1-A.sum(axis=1))
np.savez("/work/refined_backbone.npz",**D)
np.savez("/work/refined_maps.npz",**M)
E=W-A@wn
print("class-contracted kernel error",
      np.linalg.norm(M["F4"]@E)/np.linalg.norm(M["F4"]@W))
print("c4 row norms",np.linalg.norm(wn,axis=1))
print("c4 bias",bn)
print("compressed head coordinate-centering residual",
      np.linalg.norm(M["L"]@np.ones(16)+M["lb"]))
