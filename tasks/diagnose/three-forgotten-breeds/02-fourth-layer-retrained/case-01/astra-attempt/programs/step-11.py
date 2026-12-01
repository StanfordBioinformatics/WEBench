# WHY: Test robustness of class/conv4 alignment using positive weight components and analytic covariance of masked weight paths, not input activations.
import numpy as np
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=z['fc2_w']-z['fc2_w'].mean(0)
F=z['fc1_w']; A=z['conv6_w'].sum((2,3)); B=z['conv5_w'].sum((2,3)); K=dd['K']
for cpos in [False,True]:
    for p in [.25,.5,.75]:
        scores=[]; energies=[]
        for j in range(16):
            r=np.maximum(C[j],0) if cpos else C[j]
            Q=np.outer(r,r)
            for M in [F,A,B]:
                Q=M.T@(p*p*Q+p*(1-p)*np.diag(np.diag(Q)))@M
            scores.append(np.sum(Q*K)/np.trace(Q))
            energies.append(np.sum(Q*(K@K.T))/np.trace(Q))
        print('masked weight paths positive head',cpos,'p',p)
        print('self',np.array(scores)); print('norm',np.sqrt(energies))
for style in ['signed','positive_fc2','positive_each']:
    D=np.maximum(C,0) if style!='signed' else C
    for M in [F,A,B]:
        D=D@M
        if style=='positive_each': D=np.maximum(D,0)
    for keep in [1,.5,.25]:
        R=D.copy()
        if keep<1:
            for j in range(16):
                R[j,R[j]<np.quantile(R[j],1-keep)]=0
        else: R=np.maximum(R,0)
        R/=np.linalg.norm(R,axis=1,keepdims=True)
        print('\npositive-direction support',style,keep)
        print(np.einsum('ij,jk,ik->i',R,K,R))
        T=R-R.mean(0); T/=np.linalg.norm(T,axis=1,keepdims=True)
        print('centered',np.einsum('ij,jk,ik->i',T,K,T))
D=dd['signed']; Q=D@K@D.T
print('\nClass-to-class conv4 weight alignment (row is receiving direction)\n',Q)
