# WHY: Apply an exact ReLU identity before weight-only compression, retaining an exact six-unit encoding of the extracted linear logits.
import numpy as np,sys
from scipy.linalg import block_diag
sys.path.insert(0,'/work')
import foldaffine as F
S=np.load('/work/sources.npz')
D={k:v.copy() for k,v in np.load('/work/fold_margin.npz').items()}
G=np.load('/work/fold_margin_geometry.npz');P=G['P'];Cr=G['Cr']
ev,U=np.linalg.eigh(Cr);u=U[:,-1]
if u.sum()<0:u=-u
mode=u*np.sqrt(ev[-1])
fw=block_diag(S['A_fc_W'],S['B_fc_W'])@P
fb=np.r_[S['A_fc_b'],S['B_fc_b']]
newfw=np.zeros((64,128));newfb=np.zeros(64)
head=np.zeros((12,64));bias=np.zeros(12)
report={}
for s,p in enumerate(('A','B')):
    Wf=fw[64*s:64*(s+1)];bf=fb[64*s:64*(s+1)]
    H=S[p+'_head_W']-S[p+'_head_W'].mean(0)
    hb=S[p+'_head_b']-S[p+'_head_b'].mean()
    flip=Wf@mode+bf>=0
    signs=np.where(flip,-1.,1.)
    Wr=Wf*signs[:,None];br=bf*signs
    imp=(H*H).sum(0)
    wr,brr,Pr,groups=F.fold(Wr[:,:,None,None],br,imp,26,Cr,np.ones((1,1)))
    original_features=F.geometry(Wr[:,:,None,None],br,Cr,np.ones((1,1)))
    compressed_features=F.geometry(wr,brr,Cr,np.ones((1,1)))
    keep=Pr.sum(1)>0
    Pr=F.sparse_weight_map(original_features,compressed_features,Pr.argmax(1))
    Pr[~keep]=0
    tensor_err=np.sum(imp[:,None]*(original_features-Pr@compressed_features)**2)/np.sum(imp[:,None]*original_features**2)
    L=H[:,flip]@Wf[flip];lb=H[:,flip]@bf[flip]
    shift=np.maximum(-L.min(0),0)
    linearW=L+shift[None,:]
    rows=slice(32*s,32*s+6);cols=slice(6*s,6*s+6)
    newfw[rows]=linearW
    head[cols,rows]=np.eye(6)-np.ones((6,6))/6
    newfw[32*s+6:32*s+32]=wr[:,:,0,0]
    newfb[32*s+6:32*s+32]=brr
    head[cols,32*s+6:32*s+32]=H@Pr
    bias[cols]=hb+lb
    encoding_err=np.max(np.abs((np.eye(6)-np.ones((6,6))/6)@linearW-L))
    print(p,"flipped",int(flip.sum()),"residual weight error",float(tensor_err),
          "linear encoding error",float(encoding_err))
    report[p+'_flip']=flip;report[p+'_Pr']=Pr
D.update(fc_W=newfw,fc_b=newfb,head_W=head,head_b=bias)
np.savez('/work/fold_oriented.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in D.items()})
np.savez('/work/oriented_geometry.npz',**report)
print("saved /work/fold_oriented.npz",sum(v.size for v in D.values()))
