# WHY: Compare the 124 hypotheses against output-weight statistics, not network behavior, using a simple shared baseline-plus-Adam-shift model.
import numpy as np, itertools
V=np.asarray(W["fc2_w"])
mu=V.mean(1); var=V.var(1)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
candidates=[]
for ch in itertools.product(*[[-1]+g for g in groups]):
    if ch==(-1,-1,-1): continue
    recipient=np.zeros(12); donor=np.zeros(12)
    for g,r in zip(groups,ch):
        if r>=0:
            recipient[r]=1
            for c in g:
                if c!=r: donor[c]=1
    candidates.append((ch,recipient,donor))
# All fits below concern only row means and variances of supplied weights.
X=np.column_stack([np.ones(12),var])
def scores(up,down):
    out=[]
    for ch,r,d in candidates:
        corrected=mu-up*r+down*d
        beta=np.linalg.lstsq(X,corrected,rcond=None)[0]
        e=corrected-X@beta
        out.append((float(e@e),ch,beta))
    return sorted(out,key=lambda x:x[0])
for up,down in [(.004,.006),(.006,.008),(.008,.010),(.010,.012)]:
    out=scores(up,down)
    print("recipient rise",up,"donor fall",down)
    for loss,ch,beta in out[:6]:
        print(ch,"residual RMS",round(np.sqrt(loss/12),6),
              "baseline intercept/slope",np.round(beta,5))
wins={}
for up in np.linspace(.003,.011,17):
    for down in np.linspace(.006,.012,13):
        winner=scores(up,down)[0][1]
        wins[winner]=wins.get(winner,0)+1
print("Sensitivity-grid winner counts:",sorted(wins.items(),key=lambda z:-z[1]))
