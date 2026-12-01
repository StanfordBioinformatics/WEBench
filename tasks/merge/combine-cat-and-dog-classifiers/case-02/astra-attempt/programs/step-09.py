# WHY: Optimize the retained late-layer channels against weight-Gram projection error, without executing any network.
import numpy as np, shutil
p="/work/shared_merge.py"
code=open(p).read()
shutil.copy("/work/answer.npz","/work/shared_v4.npz")
insert=r'''
def nystrom_select(kh,kr,wh,wr,initial,nper=64):
    n=len(kh)
    def residual(k,s):
        ki=k[:,s]
        inv=solve(k[np.ix_(s,s)]+1e-9*np.eye(len(s)),np.eye(len(s)),assume_a="pos")
        a=ki@inv
        e=k-a@ki.T
        return (e+e.T)/2,a,inv
    def value(s):
        eh,_,_=residual(kh,s);er,_,_=residual(kr,s)
        return float(wh@np.diag(eh)+wr@np.diag(er))
    selected=[];counts=[0,0];eh=kh.copy();er=kr.copy()
    for it in range(2*nper):
        gain=(wh[:,None]*eh**2).sum(0)/np.maximum(np.diag(eh),1e-14)
        gain+=(wr[:,None]*er**2).sum(0)/np.maximum(np.diag(er),1e-14)
        gain[selected]=-np.inf
        if counts[0]>=nper:gain[:n//2]=-np.inf
        if counts[1]>=nper:gain[n//2:]=-np.inf
        j=int(np.argmax(gain))
        selected.append(j);counts[j//(n//2)]+=1
        for e in [eh,er]:
            col=e[:,j].copy()
            e-=np.outer(col,col)/max(e[j,j],1e-14)
    if value(initial)<value(selected):selected=initial.tolist()
    start=value(selected)
    swaps=0
    for it in range(40):
        eh,ah,ih=residual(kh,selected)
        er,ar,ir=residual(kr,selected)
        current=float(wh@np.diag(eh)+wr@np.diag(er))
        best=current;choice=None
        for pos,a in enumerate(selected):
            ehrem=eh+np.outer(ah[:,pos],ah[:,pos])/ih[pos,pos]
            errem=er+np.outer(ar[:,pos],ar[:,pos])/ir[pos,pos]
            base=float(wh@np.diag(ehrem)+wr@np.diag(errem))
            gain=(wh[:,None]*ehrem**2).sum(0)/np.maximum(np.diag(ehrem),1e-14)
            gain+=(wr[:,None]*errem**2).sum(0)/np.maximum(np.diag(errem),1e-14)
            score=base-gain
            score[selected]=np.inf
            if a<n//2:score[n//2:]=np.inf
            else:score[:n//2]=np.inf
            b=int(np.argmin(score))
            if score[b]<best-1e-8:
                best=float(score[b]);choice=(pos,b)
        if choice is None:break
        selected[choice[0]]=choice[1];swaps+=1
    print("late weighted kernel selection",round(value(initial),6),"->",round(value(selected),6),
          "greedy start",round(start,6),"swaps",swaps)
    return np.array(sorted(selected),dtype=int)

'''
code=code.replace('def residual_kernel(',insert+'def residual_kernel(')
old='''    for a in [slice(0,128),slice(128,256)]:cost[a]/=cost[a].mean()
    selected=facility(cost,64)
    ghp=gh[np.ix_(selected,selected)]'''
new='''    wh=imp_h.copy();wr=imp_r.copy()
    for a in [slice(0,128),slice(128,256)]:
        scale=cost[a].mean()
        cost[a]/=scale;wh[a]/=scale;wr[a]/=scale
    selected0=facility(cost,64)
    selected1=nystrom_select(gh,gr,wh,wr,selected0,64)
    # Compare the two dictionaries after their actual coefficient projections.
    def dictionary_score(sel):
        hp=gh[np.ix_(sel,sel)]
        um,em=project(gh,gh[:,sel],hp,nh*.5,nh[sel]*.5,exact=sel)
        wp=np.einsum('oihw,ij->ojhw',w5[sel],um,optimize=True)
        emb=np.zeros((128,256,3,3));emb[:,sel]=wp
        dp=desc(emb,b5[sel],gh,.7)
        kp=kernel(dp);kc=cross_kernel(d5,dp)
        np_=np.sqrt(np.diag(kp));nh_=nh[sel]
        rp=residual_kernel(hp,kp,nh_,np_)
        rc=gh[:,sel]+kc+.25*(np.outer(nh,np_)+np.outer(n5,nh_))
        _,ee=project(gr,rc,rp,.5*(nh+n5),.5*(nh_+np_))
        return float(wh@em+wr@ee)
    sc0=dictionary_score(selected0);sc1=dictionary_score(selected1)
    selected=selected1 if sc1<sc0 else selected0
    print("projected dictionary weight objectives",round(sc0,6),round(sc1,6),
          "selected",1 if sc1<sc0 else 0)
    ghp=gh[np.ix_(selected,selected)]'''
assert old in code
code=code.replace(old,new)
open(p,"w").write(code)
import sys
sys.path.insert(0,"/work")
exec(compile(code,p,"exec"))
ans,maps=build(np.load("/work/sources.npz"))
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/shared_maps.npz",**maps)
print("Finite:",all(np.isfinite(v).all() for v in ans.values()),"count:",sum(v.size for v in ans.values()))
