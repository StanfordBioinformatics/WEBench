# WHY: derive each source's constant-gate core linearization, controllable subspace, fixed points, and cross-source affine map M with residuals, validating on measured states from pass 1
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=250)

def core_lin(net):
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    H=64
    Whr=Wh[:H]; Whz=Wh[H:2*H]; Whn=Wh[2*H:]
    act=np.where(np.linalg.norm(Whr,axis=1)>0)[0]
    inact=np.setdiff1d(np.arange(H),act)
    rc=1/(1+np.exp(-(bi[:H][inact]+bh[:H][inact])))
    zc=1/(1+np.exp(-(bi[H:2*H][inact]+bh[H:2*H][inact])))
    n=len(inact)
    C=Whn[np.ix_(inact,inact)]
    Win=Wi[2*H:][inact]; bin_=bi[2*H:][inact]; bhn=bh[2*H:][inact]
    A=np.diag(zc)+np.diag(1-zc)@np.diag(rc)@C
    B=np.diag(1-zc)@Win
    c=np.diag(1-zc)@(bin_+rc*bhn)
    return dict(A=A,B=B,c=c,act=act,inact=inact,rc=rc,zc=zc,C=C,Win=Win,bin_=bin_,bhn=bhn)

LA=core_lin('A'); LB=core_lin('B')

def krylov(D,kmax=25):
    cols=[]; P=D['B']
    for k in range(kmax+1):
        cols.append(P); P=D['A']@P
    return np.hstack(cols)

KA=krylov(LA); KB=krylov(LB)
sA=np.linalg.svd(KA,compute_uv=False); sB=np.linalg.svd(KB,compute_uv=False)
print('Krylov sv A[:20]:',np.round(sA[:20],6))
print('Krylov sv B[:20]:',np.round(sB[:20],6))
rA=int(np.sum(sA>1e-9*sA[0])); rB=int(np.sum(sB>1e-9*sB[0]))
print('controllable rank A:',rA,' B:',rB)

pA=np.linalg.solve(np.eye(48)-LA['A'],pA_c:=LA['c'])
pB=np.linalg.solve(np.eye(50)-LB['A'],LB['c'])
print('fixed points: |pA|=%.5g |pB|=%.5g'%(np.linalg.norm(pA),np.linalg.norm(pB)))

UA,_,_=np.linalg.svd(KA); EA=UA[:,:rA]
UB,_,_=np.linalg.svd(KB); EB=UB[:,:rB]
Ared=EA.T@LA['A']@EA; Bred=EB.T@LB['A']@EB
print('eig A_red real:',np.round(np.sort(np.linalg.eigvals(Ared).real),5))
print('eig B_red real:',np.round(np.sort(np.linalg.eigvals(Bred).real),5))
print('eig A_red imag:',np.round(np.sort(np.linalg.eigvals(Ared).imag),5))
print('eig B_red imag:',np.sort(np.linalg.eigvals(Bred).imag))

# Markov matching M: h_B ≈ M h_A + mu
X_A=np.hstack([np.linalg.matrix_power(LA['A'],k)@LA['B'] for k in range(26)])
X_B=np.hstack([np.linalg.matrix_power(LB['A'],k)@LB['B'] for k in range(26)])
M,_,_,_=np.linalg.lstsq(X_A.T,X_B.T,rcond=None); M=M.T
R=M@X_A-X_B
print('M shape',M.shape,'markov residual rel: %.3e'%(np.linalg.norm(R)/np.linalg.norm(X_B)))
mu=pB-M@pA
print('mu norm %.5g'%np.linalg.norm(mu))
print('||M c_A - c_B||/|c_B| = %.3e'%(np.linalg.norm(M@LA['c']-LB['c'])/np.linalg.norm(LB['c'])))

# leakage diagnostic on measured states: energy outside p + span(E)
Z=np.load('/work/pass_1.npz')
for net,D,E,p in [('A',LA,EA,pA),('B',LB,EB,pB)]:
    S=Z[net+'__state'][:,:,D['inact']].reshape(-1,len(D['inact']))
    d=S-p
    proj=E@(E.T@d)
    resid=d-proj
    print('%s: measured core resid outside affine hull: rel %.3e (mean |h| %.4g)'%(
        net, np.linalg.norm(resid)/np.linalg.norm(d), np.linalg.norm(S,axis=1).mean()))
