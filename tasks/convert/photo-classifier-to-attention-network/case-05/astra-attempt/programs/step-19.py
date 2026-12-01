# WHY: Assemble the three-early-rectifier, late-correction candidate from weight factorizations and algebraic residual identities.
import numpy as np
from scipy.linalg import helmert,null_space,svd
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
T=np.load('/work/group3_tail.npz')
basis=np.zeros((64,61));basis[:62]=helmert(62,full=False).T
Bi=basis[:,:16];Bl=basis[:,16:36];Bo=basis[:,36:43];Bp=basis[:,43:]
S=Bi+Bl@F['Cl'][0]
R=basis[:,:43]@null_space((basis[:,:43].T@np.column_stack([S,Bo])).T)
Splus=np.linalg.solve(S.T@S,S.T)
eps=.001
D0=np.column_stack([eps*R,S,Bo])
D0left=np.linalg.pinv(D0)
K0=D0left@S
trans=np.eye(43)+K0@C['Lcorr']
Tmat=D0+S@C['Lcorr']
Tleft=np.linalg.solve(trans,D0left)
print('Early coordinate-change condition',np.linalg.cond(trans))
print('Early decoding identity residual',np.linalg.norm(Tleft@Tmat-np.eye(43)))
anchor=2.**18;sigma=anchor/np.sqrt(32.)
av=np.zeros(64);av[62]=anchor;av[63]=-anchor
cr=np.zeros(64);cr[62]=1/(2*anchor);cr[63]=-1/(2*anchor)
posread=np.vstack([cr,Bp.T])
E=(Tmat[:,:20]+Tmat[:,20:]@F['Ce'][0])@G['rawE']
mu=np.repeat(BG['m0'],64)
P=np.tile(av-E@mu+S@C['lc'],(64,1))+F['Z'][:,1:]@Bp.T
Qclass=helmert(8,full=False).T
params={'E':E,'P':P,'O':Qclass@Bo.T+T['lin']@Bl.T,'ob':W['fc2_b']-W['fc2_b'].mean()}
for block in range(2):
    pre=f'b{block}_'
    params.update({pre+'g1':np.full(64,sigma),pre+'be1':np.zeros(64),
                   pre+'Wq':np.zeros((64,64)),pre+'Wk':np.zeros((64,64)),
                   pre+'Wv':np.zeros((64,64)),pre+'Wo':np.zeros((64,64)),pre+'bo':np.zeros(64),
                   pre+'g2':np.full(64,sigma),pre+'be2':np.zeros(64),
                   pre+'W1':np.zeros((128,64)),pre+'b1':np.zeros(128),
                   pre+'W2':np.zeros((64,128)),pre+'b2':np.zeros(64)})
    for h in range(4):
        sl=slice(h*16,(h+1)*16)
        params[pre+'Wq'][sl]=2*F['Q'][block*4+h].T@posread
        params[pre+'Wk'][sl]=2*F['K'][block*4+h].T@posread
        if block==0:
            u,s,v=svd(F['Ce'][h+1],full_matrices=False)
            params[pre+'Wv'][sl]=(np.sqrt(s[:16])[:,None]*v[:16])@R.T/eps
            params[pre+'Wo'][:,sl]=Tmat[:,20:]@(u[:,:16]*np.sqrt(s[:16]))
        else:
            params[pre+'Wv'][sl]=Splus
            params[pre+'Wo'][:,sl]=Bl@F['Cl'][h+1]
params['b0_W1']=C['Ac']@Tleft
params['b0_b1']=C['bc']-params['b0_W1']@S@C['lc']
params['b0_W2']=S@C['Bout']
params['b0_b2']=-S@C['firstcenter']
params['b1_W1'][:121]=T['Ac']@Bl.T
params['b1_b1'][:121]=T['bc']
params['b1_W2'][:,:121]=Bo@Qclass.T@T['Bout']
bounds=np.zeros(7)
for h in range(5):
    bounds+=abs(F['Ce'][h,16:]@G['rawE'])@np.repeat(2+abs(BG['m0']),64)
bounds=np.ceil(bounds*1.01+1)
params['b1_W1'][121:]=Bo.T
params['b1_b1'][121:]=bounds
params['b1_W2'][:,121:]=-Bo
CYdiag=np.stack([C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
std=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',T['Ac'],CYdiag,T['Ac'],optimize=True),1e-12))
mean=C['meanlate']@T['Ac'].T+T['bc']
z=mean/std
mr=(std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+mean*ndtr(z)).mean(0)
centerout=T['Bout']@mr+T['lin']@C['meanlate'].mean(0)
params['b1_b2']=Bo@(bounds-Qclass.T@centerout)
params={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
np.savez('/work/answer_v2.npz',**params)
np.savez('/work/answer.npz',**params)
np.savez('/work/group3_embedding.npz',Bi=Bi,Bl=Bl,Bo=Bo,Bp=Bp,S=S,R=R,Splus=Splus,
         Tmat=Tmat,Tleft=Tleft,posread=posread,bounds=bounds,Qclass=Qclass,centerout=centerout)
print('Bookkeeping cancellation bounds',bounds)
print('Largest parameter magnitude',max(np.max(abs(a)) for a in params.values()))
print('Saved',sum(a.size for a in params.values()),'finite parameters:',all(np.isfinite(a).all() for a in params.values()))
