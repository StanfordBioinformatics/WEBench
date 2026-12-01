# WHY: Compare donor- and recipient-gated gradient alignments for each group in turn to check specificity of the A result.
import numpy as np
from scipy.special import expit,softmax
F=W['fc2_w']; H=W['fc1_w']; m=H.mean(1); Q=H-m[:,None]; Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
x=(F-F.mean(1,keepdims=True)); p=(x@U)@U.T
pr=.5*(x+p); pr-=pr.mean(0); f=x-x.mean(0)
gs=[[0,3,10],[2,4,7],[5,6,11]]; ws=[1,9,8]
gg=np.array([f[g+[w]].mean(0) for g,w in zip(gs,ws)])
ctrl=np.column_stack([np.ones(128),U,gg[:2].T,F.mean(0),np.linalg.norm(p.T,axis=1)])
uc=np.linalg.qr(ctrl)[0]
def rs(v):return v-uc@(uc.T@v)
def cc(a,b):return a@b/(np.linalg.norm(a)*np.linalg.norm(b))
for temp in [.04,.07,.1]:
    for mode in ['sigmoid','softmax']:
        s=2*expit(pr/temp) if mode=='sigmoid' else softmax(pr/temp,axis=0)*12
        M=[]; A=[]
        for g,w in zip(gs,ws):
            d=f[w]-f[g];M.append(np.array([(s[g]*d).sum(0),(s[g]*d*d).sum(0)]))
            a=2*d.mean(0);A.append(np.array([s[w]*a,s[w]*a*a]))
        def pred(t):return rs(t[0]/(t[0]**2+.6*t[1]+.01)**.5)
        total=sum(M); preds=[cc(rs(m),pred(total))]
        inc=[]
        for k in range(3):
            ot=total-M[k]; preds.append(cc(rs(m),pred(ot+A[k])))
            v=pred(ot); v/=np.linalg.norm(v); y=rs(m)-v*(v@rs(m))
            row=[]
            for val in [M[k],A[k]]:
                r=pred(ot+val); r=r-v*(v@r)
                row.append(cc(y,r))
            inc.append(row)
        print(temp,mode,'all merge or one gated as weighted (A B C):',np.round(preds,3),
              'partial cors [merge,weight] A/B/C',np.round(inc,2).tolist())
