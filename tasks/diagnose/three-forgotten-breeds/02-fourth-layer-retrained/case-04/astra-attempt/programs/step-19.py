# WHY: Measure conv4 coherence of individual downstream weight rows and aggregate using class readout weights.
import numpy as np
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=T['K'];C=W['fc2_w']-W['fc2_w'].mean(0);A=W['fc1_w'];B=W['conv6_w'].sum((2,3));D=W['conv5_w'].sum((2,3))
F5=W['conv5_w'].transpose(1,0,2,3).reshape(96,-1);G=F5@F5.T;G/=np.sqrt(np.outer(G.diagonal(),G.diagonal()))
gm=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
bg=np.stack([np.eye(96),gm,G*gm]).reshape(3,-1).T
R=K-(bg@np.linalg.lstsq(bg,K.ravel(),rcond=None)[0]).reshape(96,96)
for layer,V,P in [('conv5',D,C@A@B),('conv6',B@D,C@A),('fc1',A@B@D,C),
                  ('conv6_positive',np.maximum(B,0)@D,np.maximum(C,0)@A),
                  ('fc1_positive',np.maximum(np.maximum(A,0)@B,0)@D,C)]:
    V=V/np.linalg.norm(V,axis=1,keepdims=True)
    score=np.einsum('ij,ij->i',V@K,V)
    resid=np.einsum('ij,ij->i',V@R,V)
    print('\n',layer,'neuron score mean/std',score.mean(),score.std())
    for agg in ['signed','positive','pos_square','pos_top']:
        if agg=='signed':Q=P/np.abs(P).sum(1,keepdims=True)
        else:
            Q=np.maximum(P,0)
            if agg=='pos_square':Q=Q**2
            if agg=='pos_top':Q=Q*(Q>=np.quantile(Q,.85,axis=1,keepdims=True))
            Q/=Q.sum(1,keepdims=True)
        raw=Q@score;rs=Q@resid
        print(agg,'raw',raw,'bottom4',np.argsort(raw)[:4])
        print('   residual',rs,'bottom4',np.argsort(rs)[:4])
