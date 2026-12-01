# WHY: Analyze a possible head correction by least squares between weight products only.
import sys, numpy as np
sys.path.insert(0,'/work')
from merge_weights import D,fc_select,learned_rows
for p in ('A','B'):
    f,b,h,hb,keep,r=fc_select(p)
    oldh=D[p+'_head_W'].copy();oldh-=oldh.mean(0,keepdims=True)
    oldf=D[p+'_fc_W'];oldb=D[p+'_fc_b']
    excluded=np.setdiff1d(np.arange(64),keep)
    eligible=excluded[(oldf[excluded].sum(1)>0)&(learned_rows(oldf)[excluded]>.05)]
    x=np.c_[f,b];y=np.c_[oldf[eligible],oldb[eligible]]
    wanted=oldh[:,eligible]@y
    ridge=.15*np.mean(np.sum(x*x,axis=1))
    update=np.linalg.solve(x@x.T+ridge*np.eye(len(x)),x@wanted.T).T
    resid=wanted-update@x
    print(p,'eligible FC rows',eligible.tolist())
    print('relative correction norm',np.linalg.norm(update)/np.linalg.norm(h))
    print('tensor residual norm before/after',np.linalg.norm(wanted),np.linalg.norm(resid))
    print('new head column-norm range',np.min(np.linalg.norm(h+update,axis=0)),np.max(np.linalg.norm(h+update,axis=0)))
