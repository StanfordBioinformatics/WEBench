# WHY: Oracle-ceiling study in the surrogate: (1) fc2-only LS distillation of healthy logits from
# damaged h' (fc2 edit is unconstrained: any 12x129 matrix is rank<=12); (2) the structural
# along-u family; (3) joint fc1 rank-12 + fc2 optimization (distillation, gradient descent with
# my backprop). Measures exact gates vs healthy, and inspects the optimal E's structure
# (along-u vs perp components) to design the final weight-only formula.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from sur import CATG,BUL,HND,SUPC,SUPD
def gstat(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def report(tag,pn,ph,Yt):
    g1=gstat(pn,ph,Yt); hnd=np.isin(Yt,HND); g2=gstat(pn[hnd],ph[hnd],Yt[hnd])
    pb=[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]
    print('%-34s g1 %7.2f (%7.2f) g2 %6.2f (%6.2f) pb %s'%(tag,g1[0],g1[1],g2[0],g2[1],pb))
    return g1[0],g2[0]
for sfn in ['/work/surG2_0.npz','/work/surG2_1.npz']:
    z=np.load(sfn)
    Ah,ah,Ch,ch=z['Ah'],z['ah'],z['Ch'],z['ch']
    A2,a2,C2,c2=z['A2'],z['a2'],z['C2'],z['c2']
    Gt,Yt=z['Gt'],z['Yt']
    Hh=np.maximum(Gt@Ah.T+ah,0); Lh=Hh@Ch.T+ch
    ph=Lh.argmax(1)
    Hp=np.maximum(Gt@A2.T+a2,0); L2=Hp@C2.T+c2
    print('\n==== %s healthy=%.3f'%(sfn,(ph==Yt).mean()))
    report('damaged',L2.argmax(1),ph,Yt)
    # ---- fc2-only LS ceiling ----
    X=np.hstack([Hp,np.ones((len(Hp),1))])
    E=np.zeros((12,128)); ee=np.zeros(12)
    for j in range(12):
        y=Lh[:,j]-L2[:,j]
        sol,*_=np.linalg.lstsq(X,y,rcond=None)
        E[j]=sol[:128]; ee[j]=sol[128]
    Lr=Hp@(C2+E).T+(c2+ee)
    report('fc2-LS-ceiling',Lr.argmax(1),ph,Yt)
    print('   E rownorms:',np.linalg.norm(E,axis=1).round(2),'|e|:',ee.round(2))
    ucat=(C2[0]-C2[SUPC].mean(0)); ucat/=np.linalg.norm(ucat)
    udog=(C2[11]-C2[SUPD].mean(0)); udog/=np.linalg.norm(udog)
    P=Hp@ucat; Q=Hp@udog
    print('   E along-u: cat',np.round(E@ucat,2),' dog',np.round(E@udog,2))
    En=E-(np.outer(E@ucat,ucat)+np.outer(E@udog,udog))
    print('   E perp norms:',np.linalg.norm(En,axis=1).round(2))
    # ---- structural family ceiling: E_j = a_j ucat + b_j udog + e_j (LS) ----
    Xs=np.stack([np.ones(len(Hp)),P,Q],1)
    ab=np.zeros((12,3))
    for j in range(12):
        y=Lh[:,j]-L2[:,j]
        ab[j]=np.linalg.lstsq(Xs,y,rcond=None)[0]
    Lr2=Hp@(C2+np.outer(ab[:,1],ucat)+np.outer(ab[:,2],udog)).T+(c2+ab[:,0])
    report('fc2-3dir-LS(cat,keepbias)',Lr2.argmax(1),ph,Yt)
    print('   ab:',ab.round(2))
    # ---- joint fc1 rank12 + fc2: distillation by gradient descent ----
    rng=np.random.default_rng(0)
    k=12
    U1=rng.standard_normal((128,k))*0.01; V1=rng.standard_normal((k,129))*0.01
    C3=C2.copy(); c3=c2.copy()
    params={'U1':U1,'V1':V1,'C':C3,'c':c3}
    lr=3e-3
    N=len(Gt)
    for it in range(400):
        A2e=A2+U1@V1[:,:128]; a2e=a2+U1@V1[:,128]
        Z=Gt@A2e.T+a2e; H=np.maximum(Z,0)
        L=H@C3.T+c3
        D=(L-Lh)/N
        gC=H.T@D; gC=gC.T; gc=D.sum(0)
        B=(D@C3)*(Z>0)
        gA=B.T@Gt; ga=B.sum(0)
        gU1=gA@V1[:,:128]+np.outer(ga,V1[:,128])
        gV1=U1.T@gA*0  # placeholder
        gV1w=(U1.T@gA)  # dA part: U1.T @ gA -> (k,128)
        gV1=np.hstack([gV1w,np.outer(U1.T@ga,np.ones(1)).ravel().reshape(1,1)*0+ (U1.T@ga).reshape(k,1)*np.ones((1,1))]) if False else None
        # correct V1 grad: dLoss/dV1 = U1^T gA (for w cols) and U1^T ga (bias col)
        gV1=np.concatenate([gV1w,(U1.T@ga)[:,None]],axis=1)
        for key,g in [('U1',gU1),('V1',gV1),('C',gC),('c',gc)]:
            params[key]-=lr*g/np.maximum(1,np.linalg.norm(g)/50)
        if it%100==0:
            A2e=A2+params['U1']@params['V1'][:,:128]; a2e=a2+params['U1']@params['V1'][:,128]
            H=np.maximum(Gt@A2e.T+a2e,0); L=H@params['C'].T+params['c']
            print('   it%d mse=%.4f'%(it,((L-Lh)**2).mean()))
    A2e=A2+params['U1']@params['V1'][:,:128]; a2e=a2+params['U1']@params['V1'][:,128]
    Hf=np.maximum(Gt@A2e.T+a2e,0); Lf=Hf@params['C'].T+params['c']
    report('fc1rank12+fc2 distill',Lf.argmax(1),ph,Yt)
    print('   fc1 edit sv:',np.linalg.svd(params['U1']@params['V1'][:,:128],compute_uv=False).round(2))
