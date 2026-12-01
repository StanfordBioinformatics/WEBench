# WHY: Strengthen paired-ReLU disjunctions with valid phase-dependent difference bounds, then verify the same entire activation cell.
from pathlib import Path
p=Path("/work/cell_solver.py")
s=p.read_text().replace('method="highs")','method="highs",options={"threads":2})')
needle='    AAm=np.vstack([np.array(AAm),np.pad(C[:,1:],((0,0),(0,nf)))])'
extra=r'''
    # Differential big-M constraints use the much smaller bounds on paired preactivation differences.
    fmap={n1+r:nv+j for j,r in enumerate(free2)}
    fmap.update({n2+r:nv+len(free2)+j for j,r in enumerate(free3)})
    def phase_expr(col):
        val=np.zeros(1+nt)
        if col in fmap:val[1+fmap[col]]=1
        elif col<n2:val[0]=1 if L2[col-n1]>=0 else 0
        else:val[0]=1 if L3[col-n2]>=0 else 0
        return val
    for layer,pairs in ((2,m["delta2"]),(3,m["delta3"])):
        for pair in pairs:
            ca,cb,k=pair[:3]
            if layer==2:
                pre=P2[ca-n1]-k*P2[cb-n1]
                low=linprog(pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,
                            method="highs",options={"threads":2})
                high=linprog(-pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,
                             method="highs",options={"threads":2})
                ld=max(0,pre[0]+low.fun-1e-9);ud=min(pair[3],pre[0]-high.fun+1e-9)
            else:
                pre=P3[ca-n2]-k*P3[cb-n2]
                low=linprog(pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,
                            method="highs",options={"threads":2})
                high=linprog(-pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,
                             method="highs",options={"threads":2})
                ld=max(pair[3],pre[0]+low.fun-1e-9);ud=min(pair[4],pre[0]-high.fun+1e-9)
            assert low.success and high.success
            ld=min(ld,0.);ud=max(ud,0.)
            outdelta=np.zeros(1+nt);outdelta[:1+nv]=R[ca]-k*R[cb]
            predelta=np.zeros(1+nt);predelta[:len(pre)]=pre
            pa=phase_expr(ca);pb=phase_expr(cb)
            cuts=[outdelta-ud*pa,-outdelta+ld*pb,
                  outdelta-predelta-ld*pa,-outdelta+predelta+ud*pb]
            cuts[2][0]+=ld
            cuts[3][0]-=ud
            for cut in cuts:
                AAm.append(cut[1:]);rrm.append(-cut[0])
'''
assert needle in s
s=s.replace(needle,extra+'\n'+needle)
p.write_text(s)
import sys,time
sys.path.insert(0,"/work")
from cell_solver import verify_cell
t=time.time()
result=verify_cell(0,0,90,1.05)
print("total seconds",time.time()-t,"result",result)
