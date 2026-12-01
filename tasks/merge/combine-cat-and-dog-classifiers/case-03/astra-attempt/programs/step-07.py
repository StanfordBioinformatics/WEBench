# WHY: Finish a merged candidate using only source tensors, channel geometry, and positive-homogeneity transformations.
from pathlib import Path
code=r'''
def build_rest(S,E,I, outpath, block_mix=.6):
    w3=E['w3'];b3=E['b3'];C2=E['C2']
    R3=spatial_metric(1,7,1.0);R4=spatial_metric(7,1,1.0)
    F3=geometry(w3,b3,C2,R3);m3=np.maximum(np.linalg.norm(F3,axis=1),1e-8)
    q3=F3/m3[:,None]
    w3n=w3/m3[:,None,None,None];b3n=b3/m3
    w4=np.r_[S['A_c4_W'],S['B_c4_W']]*m3[:,None,None,None]
    b4=np.r_[S['A_c4_b'],S['B_c4_b']]
    F4=geometry(w4,b4,np.ones((1,1)),R4)
    mh=np.maximum(np.linalg.norm(F4,axis=1),1e-8)
    q4=F4/mh[:,None]
    Ch=.2*np.ones((256,256))+.8*cone_metric(F3)*cone_metric(F4)
    w5=blockconv(S['A_c5_W'],S['B_c5_W'])
    b5=np.r_[S['A_c5_b'],S['B_c5_b']]
    R5=spatial_metric(3,3,1.0)
    F5=geometry(w5*mh[None,:,None,None],b5,Ch,R5)
    Fsig=np.concatenate([q3*mh[:,None]*np.sqrt(block_mix),
                         q4*mh[:,None]*np.sqrt(1-block_mix),F5],1)
    mr=np.maximum(np.linalg.norm(Fsig,axis=1),1e-8)
    imp=I['r']+(I['h']-I['r'])*(mh/mr)**2
    _,P,groups,cs=partition(Fsig,imp,128)
    sal=imp*mr**2
    Avg=np.zeros((128,256));Avg3=np.zeros_like(Avg)
    for j,g in enumerate(groups):
        a=sal[g];Avg[j,g]=a/a.sum()
        a3=a*(mh[g]/mr[g])**2
        Avg3[j,g]=a3/a3.sum()
    nw3=np.einsum('jo,oihw->jihw',Avg3,w3n,optimize=True)
    nb3=Avg3@b3n
    norm3=np.maximum(np.linalg.norm(geometry(nw3,nb3,C2,R3),axis=1),1e-8)
    nw3/=norm3[:,None,None,None];nb3/=norm3
    nw4=np.einsum('jo,oihw->jihw',Avg,w4/mr[:,None,None,None],optimize=True)
    nb4=Avg@(b4/mr)
    nw5=np.einsum('jo,oihw->jihw',Avg/mr[None,:],input_map(w5,P),optimize=True)
    nb5=Avg@(b5/mr)
    att=np.r_[S['A_att_v'],S['B_att_v']]@P*.5
    fw=blockconv(S['A_fc_W'][:,:,None,None],S['B_fc_W'][:,:,None,None])
    fw=input_map(fw,P);fb=np.r_[S['A_fc_b'],S['B_fc_b']]
    print('residual fold cosine quantiles',np.round(np.quantile(cs,[0,.1,.25,.5,.75,1]),3))
    print('residual groups cross-source',sum(any(i<128 for i in g) and any(i>=128 for i in g) for g in groups),
          'sizes',np.bincount([len(g) for g in groups]).tolist())

    # A weight-space metric for the final affine layer, including both residual paths.
    NF3=geometry(nw3,nb3,C2,R3);NF4=geometry(nw4,nb4,np.ones((1,1)),R4)
    nh=np.linalg.norm(NF4,axis=1)
    NCh=.2*np.ones((128,128))+.8*cone_metric(NF3)*cone_metric(NF4)
    NF5=geometry(nw5*nh[None,:,None,None],nb5,NCh,R5)
    ng=np.linalg.norm(NF5,axis=1)
    Cr=NCh*nh[:,None]*nh[None,:]+cone_metric(NF5)*ng[:,None]*ng[None,:]
    Cr=.8*Cr+.2*np.diag(np.diag(Cr))
    fwn=[];fbn=[];Pfs=[]
    for start in (0,64):
        wa,ba,pf,gf=fold(fw[start:start+64],fb[start:start+64],I['fc'][start:start+64],
                         32,Cr,np.ones((1,1)))
        fwn.append(wa[:,:,0,0]);fbn.append(ba);Pfs.append(pf)
    from scipy.linalg import block_diag
    Pf=block_diag(*Pfs)
    ha=S['A_head_W']-S['A_head_W'].mean(0)
    hb=S['B_head_W']-S['B_head_W'].mean(0)
    head=block_diag(ha,hb)@Pf
    bias=np.r_[S['A_head_b']-S['A_head_b'].mean(),
               S['B_head_b']-S['B_head_b'].mean()]
    D={k:E[k] for k in ['c1_W','c1_b','c2_W','c2_b']}
    D.update(c3_W=nw3,c3_b=nb3,c4_W=nw4,c4_b=nb4,c5_W=nw5,c5_b=nb5,
             att_v=att,fc_W=np.r_[tuple(fwn)],fc_b=np.r_[tuple(fbn)],head_W=head,head_b=bias)
    D={k:np.asarray(v,dtype=np.float64) for k,v in D.items()}
    np.savez(outpath,**D)
    np.savez(outpath.replace('.npz','_geometry.npz'),P=P,Pf=Pf,Cr=Cr,Avg=Avg,Avg3=Avg3)
    print('saved',outpath,'numbers',sum(v.size for v in D.values()),
          'finite',all(np.isfinite(v).all() for v in D.values()))
    return D
'''
with open('/work/foldlib.py','a') as f:f.write(code)
import sys,numpy as np
sys.path.insert(0,'/work')
from foldlib import *
S=np.load('/work/sources.npz');E=dict(np.load('/work/early.npz'))
I={k[4:]:v for k,v in E.items() if k.startswith('imp_')}
D=build_rest(S,E,I,'/work/fold_joint.npz')
