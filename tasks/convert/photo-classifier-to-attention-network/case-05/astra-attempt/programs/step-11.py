# WHY: Write a complete target network from the stated tensor-factorization design, without running it.
import numpy as np
from scipy.linalg import helmert, null_space
W=np.load('/work/source_weights.npz')
F=np.load('/work/two_stage_factors.npz')
G=np.load('/work/bias_geometry.npz')
C=np.load('/work/centering_proxy.npz')
H=np.load('/work/kernel_geometry.npz')['H']
basis=np.zeros((64,61)); basis[:62]=helmert(62,full=False).T
Bi=basis[:,:16]; Bl=basis[:,16:36]; Bo=basis[:,36:43]; Bp=basis[:,43:61]
S=Bi+Bl@F['Cl'][0]
Sd=basis[:,:43].T@S
R=basis[:,:43]@null_space(Sd.T)
Splus=np.linalg.solve(S.T@S,S.T)
print('Basis orthogonality residual',np.linalg.norm(basis.T@basis-np.eye(61)))
print('Raw/feature separation residual',np.linalg.norm(R.T@S))
eps=.001
anchor=2.**18
sigma=anchor/np.sqrt(32.)
anchorvec=np.zeros(64); anchorvec[62]=anchor; anchorvec[63]=-anchor
constread=np.zeros(64); constread[62]=1/(2*anchor); constread[63]=-1/(2*anchor)
posread=np.vstack([constread,Bp.T])
mu=np.repeat(G['m0'],64)
rbias=C['rmean']-F['Ce'].sum(0)@F['rawE']@mu
params={
    'E':eps*R@F['rawE']+S@F['Ce'][0]@F['rawE'],
    'P':np.tile(anchorvec+S@rbias,(64,1))+F['Z'][:,1:]@Bp.T,
    'O':helmert(8,full=False).T@Bo.T,
    'ob':W['fc2_b']-W['fc2_b'].mean()
}
for block in range(2):
    pre=f'b{block}_'
    params.update({
        pre+'g1':np.full(64,sigma),pre+'be1':np.zeros(64),
        pre+'Wq':np.zeros((64,64)),pre+'Wk':np.zeros((64,64)),
        pre+'Wv':np.zeros((64,64)),pre+'Wo':np.zeros((64,64)),pre+'bo':np.zeros(64),
        pre+'g2':np.full(64,sigma),pre+'be2':np.zeros(64),
        pre+'W1':np.zeros((128,64)),pre+'b1':np.zeros(128),
        pre+'W2':np.zeros((64,128)),pre+'b2':np.zeros(64)
    })
    for head in range(4):
        sl=slice(head*16,(head+1)*16)
        params[pre+'Wq'][sl]=2*F['Q'][block*4+head].T@posread
        params[pre+'Wk'][sl]=2*F['K'][block*4+head].T@posread
        if block==0:
            params[pre+'Wv'][sl]=F['Ce'][head+1]@R.T/eps
            params[pre+'Wo'][:,sl]=S
        else:
            params[pre+'Wv'][sl]=Splus
            params[pre+'Wo'][:,sl]=Bl@F['Cl'][head+1]
params['b0_W1'][:64]=F['Fdec']@R.T/eps
params['b0_b1'][:64]=np.tile(W['conv1_b'],2)
params['b0_W1'][64:]=-2*F['decode2']@Splus
B=np.column_stack([.5*F['Vc'][:32].T,.5*F['Vc'][:32].T,F['Vc'][32:].T])
params['b0_W2']=S@B
params['b0_b2']=-S@C['first_center']
H7=helmert(8,full=False)@H
params['b1_W1']=F['U']@Bl.T
params['b1_b1']=C['delta6']
params['b1_W2']=Bo@H7
params['b1_b2']=-Bo@H7@C['center6']
params={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
np.savez('/work/answer_v1.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/embedding_geometry.npz',basis=basis,Bi=Bi,Bl=Bl,Bo=Bo,Bp=Bp,S=S,R=R,Splus=Splus)
print('Saved',len(params),'arrays;',sum(a.size for a in params.values()),'numbers')
print('All parameters finite:',all(np.isfinite(a).all() for a in params.values()))
