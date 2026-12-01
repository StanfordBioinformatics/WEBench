# WHY: Compile the stated algebraic design into the exact submission schema and verify parameter-level identities.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.linalg import helmert
w=np.load('/work/source_weights.npz'); p=np.load('/work/patch_final.npz')
s=np.load('/work/state_design.npz'); a=np.load('/work/first_attention_refined.npz')
pos=np.load('/work/position_final.npz'); meta=np.load('/work/meta_final.npz')
centers=np.load('/work/centers_finite.npz')
# Orthogonal signal, positional, and normalization-anchor coordinates.
U=np.zeros((64,61)); U[:62]=helmert(62,full=False).T
UA=U[:,:20]; US=U[:,20:58]; UC=US[:,31:]
u4=np.r_[np.ones(62),-31.,-31.]/np.sqrt(1984)
UP=np.column_stack([U[:,58:61],u4])
extractP=UP.copy()
extractP[:,3]=0; extractP[:62,3]=1/(62*u4[0])
anchor=np.r_[np.zeros(62),1.,-1.]/np.sqrt(2)
anchor_size=65536.; pos_scale=8.
J=s['J']; L=s['L']; R=a['Rmix']; Blin=a['Blin']
beta=pos['beta']; decoder=s['decoder']; decinv=np.linalg.pinv(decoder)
meanpatch=np.repeat(p['color'],64)
Dread=UA.T-R@US.T
out={}
out['E']=UA@p['E']
out['P']=(anchor_size*anchor[None,:]+pos_scale*pos['Bpos'][:,1:]@UP.T
          +beta@US.T+(beta@R.T-p['E']@meanpatch)@UA.T)
def init_block(l):
    prefix=f'b{l}_'
    for key in ['g1','be1','bo','g2','be2','b2']: out[prefix+key]=np.zeros(64)
    out[prefix+'g1'][:]=anchor_size/8
    out[prefix+'g2'][:]=anchor_size/8
    for key in ['Wq','Wk','Wv','Wo']: out[prefix+key]=np.zeros((64,64))
    out[prefix+'W1']=np.zeros((128,64)); out[prefix+'b1']=np.zeros(128)
    out[prefix+'W2']=np.zeros((64,128))
def write_positional_qk(l,params):
    Q=out[f'b{l}_Wq']; K=out[f'b{l}_Wk']
    er,ec,er2,ec2=(extractP[:,j]/pos_scale for j in range(4))
    for head,(sr,sc,dr,dc) in enumerate(params):
        k=head*16
        Q[k]=2*er/sr; K[k]=2*er/sr
        Q[k+1]=2*ec/sc; K[k+1]=2*ec/sc
        Q[k+2]=2*anchor/anchor_size
        K[k+2]=2*(dr*er/(sr*sr)+dc*ec/(sc*sc)-er2/(2*sr*sr)-ec2/(2*sc*sc))
for l in range(2): init_block(l)
write_positional_qk(0,a['params']); write_positional_qk(1,s['params'])
for head,C in enumerate(a['coefficients']):
    u,sv,vt=np.linalg.svd(C,full_matrices=False)
    left=u[:,:16]*np.sqrt(sv[:16])[None,:]
    right=np.sqrt(sv[:16])[:,None]*vt[:16]
    ix=slice(16*head,16*(head+1))
    out['b0_Wv'][ix]=right@Dread
    out['b0_Wo'][:,ix]=(US+UA@R)@left
for head,K in enumerate(s['K']):
    u,sv,vt=np.linalg.svd(K,full_matrices=False)
    left=u[:,:16]*np.sqrt(sv[:16])[None,:]
    right=np.sqrt(sv[:16])[:,None]*vt[:16]
    ix=slice(16*head,16*(head+1))
    out['b1_Wv'][ix]=right@US.T
    out['b1_Wo'][:,ix]=US@left
out['b0_W1']=p['A']@Dread
out['b0_b1']=p['F']@meanpatch+np.tile(w['conv1_b'],4)
out['b0_W2']=US@J
out['b0_b2']=-US@J@np.tile(centers['c1'],4)
out['b1_W1']=L@US.T+Blin@UA.T+pos['coef'][1:].T@extractP.T/pos_scale
out['b1_b1']=pos['coef'][0].copy()
out['b1_W2']=UC@decinv@meta['readout']
OE=-(meta['readout'][:,64:]*meta['gate3'][None,:])@Blin[64:]
out['O']=decoder@UC.T+OE@UA.T
out['ob']=w['fc2_b'].copy()
beta_after=beta.copy()
for Ah,Kh in zip(s['attention'],s['K']): beta_after+=Ah@beta@Kh.T
position_class=(beta_after[:,31:]@decoder.T+(beta@R.T)@OE.T).mean(0)
out['b1_b2']=UC@decinv@(-meta['readout']@meta['centers']-position_class)
out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
assert len(out)==30
assert sum(v.size for v in out.values())==83464
assert all(np.isfinite(v).all() for v in out.values())
np.savez('/work/answer.npz',**out)
# These are identities between parameter matrices, not forward passes.
print('parameter count',sum(v.size for v in out.values()),'arrays',len(out))
print('first-MLP context cancellation norm',np.linalg.norm(out['b0_W1']@out['b0_Wo']))
print('nonlinear readout reconstruction error',np.linalg.norm(out['O']@out['b1_W2']-meta['readout']))
expected=-(meta['readout'][:,64:]*meta['gate3'][None,:])@L[64:]
actual=np.c_[np.zeros((8,31)),decoder]
print('linear readout identity error',np.linalg.norm(actual-expected))
print('largest absolute parameter',max(np.max(np.abs(v)) for v in out.values()))
print('file bytes',os.path.getsize('/work/answer.npz'))
with open('/work/design_notes.txt','w') as f:
    f.write('Weight-only conversion; no network outputs used for construction or selection.\n'
            'Retains sampled conv1 rectifiers, conv2 rectifiers, and damped conv3 corrections.\n'
            'Uses finite-grid bias cancellation, weight-Gram slopes, rank-38 kernel factors,\n'
            'two positional attention operators, affine residual recovery, and an LN anchor.\n'
            'Private-photograph agreement has not been measured.\n')
