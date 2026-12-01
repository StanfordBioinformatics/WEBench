# WHY: Align unmatched symbolic expressions using their coefficients and inspect exact residuals.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
for l in [2,3]:
    h=S["history"][l-1]
    members=collections.defaultdict(list)
    for n in ["A","B"]:
        for i in range(256):
            if S["cert"][n]["kind"][l-1,i]==2:
                members[int(S["cert"][n]["group"][l-1,i])].append((n,i))
    eks=np.array([g["e"] for g in h["groups"]],dtype=float)
    print("layer",l,"nonzero e counts",collections.Counter(np.count_nonzero(eks,axis=1)))
    print("layer",l,"x part nonzero",np.count_nonzero(eks[:,1:17],axis=1).min(),
          np.count_nonzero(eks[:,1:17],axis=1).max())
    only={}
    for n in ["A","B"]:
        only[n]=[k for k,m in members.items() if set(a for a,i in m)=={n}]
    a,b=eks[only["A"]],eks[only["B"]]
    an=np.linalg.norm(a,axis=1); bn=np.linalg.norm(b,axis=1)
    sim=(a/an[:,None])@(b/bn[:,None]).T
    ri,ci=linear_sum_assignment(-sim)
    print("assigned cosine min/quantiles/max",np.quantile(sim[ri,ci],[0,.1,.5,.9,1]))
    if l==2:
        pairs=[]
        for ia,ib in zip(ri,ci):
            ka,kb=only["A"][ia],only["B"][ib]
            ea=np.array(h["groups"][ka]["e"],dtype=object)
            eb=np.array(h["groups"][kb]["e"],dtype=object)
            # Find the common coordinate ratio that matches most coordinates exactly.
            from fractions import Fraction
            ratios=collections.Counter(Fraction(int(eb[j]),int(ea[j]))
                for j in range(len(ea)) if ea[j] and eb[j] and int(ea[j])*int(eb[j])>0)
            r,count=ratios.most_common(1)[0]
            residual=[(h["variables"][j],int(eb[j])*r.denominator-int(ea[j])*r.numerator)
                      for j in range(len(ea)) if int(eb[j])*r.denominator != int(ea[j])*r.numerator]
            pairs.append((ka,kb,r,residual,sim[ia,ib]))
        print("residual term counts",collections.Counter(len(p[3]) for p in pairs))
        for p in sorted(pairs,key=lambda p:len(p[3]))[:20]:
            print("pair",p[0],members[p[0]],p[1],members[p[1]],"ratio",p[2],
                  "cosine",p[4],"residual",p[3][:24])
        pickle.dump(pairs,open("/work/layer2_pairs.pkl","wb"))
        print("example e",h["groups"][only["A"][0]]["e"])
