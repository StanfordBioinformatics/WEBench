# WHY: Write the final weight-only merge, with a contrast-magnitude tensor correction, partial within-pair scatter subtraction and slight target preference.
import numpy as np
exec(open('/work/geometry.py').read())
exec(open('/work/merge.py').read())
exec(open('/work/scatter.py').read())
B=W['fc2_w']; b=W['fc2_b']; src,tgt=W['redirect'].astype(int).T
M=(B[tgt]+B[src])*.5; D=(B[tgt]-B[src])*.5
mb=(b[tgt]+b[src])*.5; db=(b[tgt]-b[src])*.5
R=getR(W)
metrics=[(.55,descriptors(W,R,gain=2.5)),
         (.30,direct(W,R,gain=2.5)),
         (.15,direct(W,getR(W,upstream=.1,dc=.15,shrink=.22),mg=.52,gain=2.5))]
G=np.zeros((128,128)); rhs=np.zeros_like(D)
K=np.zeros_like(G); radial=np.zeros(128); slope=np.zeros(len(src))
for mass,(r,L,Q) in metrics:
    V=D@L
    K0=gram(L)+gram(Q)
    dl=np.diag(K0)
    reg=.11*dl+.055*dl.mean()
    Km=K0+np.diag(reg)
    width=np.sqrt(np.einsum('ij,ij->i',D@Km,D)+.28**2)
    asym=np.clip(.52*(D@r+db/2.5)/width,-.8,.8)
    ph=np.exp(-.5*asym**2)/np.sqrt(2*np.pi)
    slope+=mass*(2*ndtr(asym)-1)
    # Even tensor of the pair contrast axis; use a slightly broadened magnitude at a weak contrast.
    direction=V/width[:,None]
    even=(1.06*np.sqrt(2)*ph/width)[:,None]*outerrows(V)
    # First signed/even cross term (contract the contrast's own even tensor with its signed axis).
    T=(D@Q).reshape(len(D),L.shape[1],L.shape[1])
    Tu=np.einsum('ijk,ik->ij',T,direction)
    uTu=np.einsum('ij,ij->i',Tu,direction)
    odd=.75*(np.sqrt(2)*ph)[:,None]*(2*Tu+((asym**2-1)*uTu)[:,None]*direction)
    radius=2*ph*width-.75*np.sqrt(2)*ph*asym*uTu
    # Local routing prior for directions not well determined by the outer products.
    orientation=(direction@L.T)/np.maximum(np.linalg.norm(L,axis=1),1.e-10)
    prior=D*(.82*orientation+.18*np.tanh(D/np.sqrt(np.mean(D**2,axis=1,keepdims=True))))
    G+=mass*(Km+np.outer(r,r))
    rhs+=mass*(even@Q.T+odd@L.T+np.outer(radius,r)+prior*reg)
    K+=mass*Km; radial+=mass*r
C=np.linalg.solve(G,rhs.T).T
rem,normshift,pairdisp=scatter(W,K,gain=2.6)
mag=.90; sub=.60
tilt=.10+mag*np.clip(slope,-.23,.23)
# Preserve the radial loading when changing a midpoint direction; express scale offsets homogeneously.
offset=sub*(rem@radial+normshift/2.6)+(1-mag)*pairdisp/2.6
merged=M+tilt[:,None]*D+mag*C-sub*rem+offset[:,None]/radial.sum()
bias=mb+tilt*db
out=np.zeros_like(B,dtype=np.float64); ob=np.full(20,-1e5,dtype=np.float64)
out[tgt]=merged-merged.mean(0)
ob[tgt]=bias-bias.mean()
np.savez('/work/answer.npz',new_fc2_w=out,new_fc2_b=ob)
np.set_printoptions(precision=3,suppress=True)
print('active units',tgt)
print('centered row norms',np.linalg.norm(out[tgt],axis=1))
print('active coefficient range',out.min(),out.max(),'active biases',ob[tgt])
print('max residual target-row sum',np.abs(out[tgt].sum(0)).max())
