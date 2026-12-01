# WHY: Compare common incoming weights for private donor-supporting units across groups, controlling descriptively for structural selectivity.
import numpy as np
from scipy.special import softmax, expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W['fc2_w']; H=W['fc1_w']; Fc=F-F.mean(1,keepdims=True); hmean=H.mean(1)
Q=H-hmean[:,None]; Q-=Q.mean(0); U,S,Vh=np.linalg.svd(Q,full_matrices=False)
u=U[:,:10]; pref=(Fc@u)@u.T
G=[[0,3,10],[2,4,7],[5,6,11]]; ws=[1,9,8]
for descr,scores in [('raw row',Fc),('incoming selectivity',pref),('mix',.5*(Fc+pref))]:
    scores=scores-scores.mean(0); probs=softmax(scores/.04,axis=0)
    print(descr)
    for ds,w in zip(G,ws):
        pen=((Fc[ds]-Fc[w])*probs[ds]).sum(0)
        ix=pen.argsort()[-16:]; iy=pen.argsort()[-8:];
        sd=probs[ds].sum(0)
        print('w',w,'top 16/8 private-unit H mean x1000:',np.round(hmean[ix].mean()*1000,1),np.round(hmean[iy].mean()*1000,1),
              'pref concentration',np.round(sd[ix].mean(),2),'penalty',np.round(pen[ix].mean(),3),
              'unit bias',round(W['fc1_b'][ix].mean(),3))
    print('recipient-specific where donor odds low and recipient high')
    for ds,w in zip(G,ws):
        boost=((Fc[w]-Fc[ds])*probs[w]).mean(0)
        ix=boost.argsort()[-16:]
        print('w',w,'H mean x1000',round(1000*hmean[ix].mean(),1),'recipient prob',round(probs[w,ix].mean(),2),'other groups winner weights',np.round(F[np.ix_(ws,ix)].mean(1),3))
