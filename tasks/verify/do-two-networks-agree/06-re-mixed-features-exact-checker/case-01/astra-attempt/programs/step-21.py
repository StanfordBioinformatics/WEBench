# WHY: Perform activation-region LP optimization using solver-returned activation
# patterns. All network quantities remain affine expressions in 16 free variables.
from pathlib import Path
code=r'''
import pickle, numpy as np, time
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
threadpool_limits(limits=2)

class RegionLP:
    def __init__(self):
        with open('/work/symbolic.pkl','rb') as f:self.data=pickle.load(f)
        with open('/work/alignment.pkl','rb') as f:self.al=pickle.load(f)
        with open('/work/paired_model.pkl','rb') as f:self.model=pickle.load(f)
        self.keys=[np.array(k,float) for k in self.al['keys']]
        self.nodes=self.model['nodes']
        self.mutable=[i for i,n in enumerate(self.nodes) if n['act'][0] is not None]
        self.off=[h['d'] for h in self.data['hist']]
        self.residual=np.array([list(r) for a,b,ratio,r in self.al['pairs2']],float)
        self.a2=[a for a,b,ratio,r in self.al['pairs2']]
        self.a3=[a for a,b,ratio in self.al['pairs3']]
        self.C32=self.keys[2][np.ix_(self.a3,[self.off[1]+a for a in self.a2])]
        y=np.array(self.data['Y']['A'][0],float)/(2.**self.data['yq']['A'])
        self.y2=y[[self.off[1]+a for a in self.a2]]
        self.y3=y[[self.off[2]+a for a in self.a3]]
        self.cache={}
    def seed(self):
        with open('/work/seed_model.pkl','rb') as f:sm=pickle.load(f)
        with open('/work/seed_result.pkl','rb') as f:sr=pickle.load(f)
        states={}
        for n in sm['nodes']:
            j,v=n['act']
            states[n['col']]=int(round(sr.x[j])) if j is not None else int(v)
        return np.array([states[n['col']] for n in self.nodes],dtype=np.uint8)
    def expressions(self,pattern):
        st=[np.zeros(len(k),dtype=np.uint8) for k in self.keys]
        for v,n in zip(pattern,self.nodes):st[n['layer']][n['k']]=v
        for a,b,r,rr in self.al['pairs2']:st[1][b]=st[1][a]
        for a,b,r in self.al['pairs3']:st[2][b]=st[2][a]
        e1=self.keys[0]
        g1=e1*st[0][:,None]
        e2=self.keys[1][:,:17]+self.keys[1][:,17:]@g1
        g2=e2*st[1][:,None]
        e3=(self.keys[2][:,:17]+self.keys[2][:,17:self.off[1]]@g1
            +self.keys[2][:,self.off[1]:]@g2)
        # Difference polynomial, without cancellation of large baseline outputs.
        d2=(self.residual[:,17:]@g1)*st[1][self.a2,None]
        d3=(self.C32@d2)*st[2][self.a3,None]
        gap=self.y2@d2+self.y3@d3
        rows=np.vstack([e*(1.-2.*s[:,None]) for e,s in zip([e1,e2,e3],st)])
        norms=np.maximum(1.,np.max(np.abs(rows),axis=1))
        rows/=norms[:,None]
        return rows,gap
    def solve(self,pattern,sign=1):
        key=(np.packbits(pattern).tobytes(),sign)
        if key in self.cache:return self.cache[key]
        rows,gap=self.expressions(pattern)
        res=linprog(-sign*gap[1:],A_ub=rows[:,1:],b_ub=-rows[:,0],
                    bounds=[(-1.,1.)]*16,method='highs',
                    options={'threads':2,'primal_feasibility_tolerance':1e-8,
                             'dual_feasibility_tolerance':1e-8})
        if res.success:
            score=float(sign*gap[0]-res.fun)
            out=(score,res.x.copy())
        else:
            out=(-np.inf,None)
        self.cache[key]=out
        return out
    def climb(self,seed,sign=1,rounds=12):
        p=seed.copy();score,point=self.solve(p,sign)
        print('Initial regional optimum',score,'sign',sign,flush=True)
        best=(score,p.copy(),point)
        start=time.time()
        for step in range(rounds):
            bestnext=(-np.inf,None,None)
            feasible=0
            for i in self.mutable:
                pp=p.copy();pp[i]^=1
                s,x=self.solve(pp,sign)
                feasible+=np.isfinite(s)
                if s>bestnext[0]:bestnext=(s,pp,x)
                if s>1.05:
                    print('Qualifying LP region found:',s,'step',step,'flip',i,flush=True)
                    np.save('/work/region_lp_candidate.npy',np.clip(x,-1,1).reshape(1,16))
                    with open('/work/region_lp_witness.pkl','wb') as f:
                        pickle.dump(dict(pattern=pp,sign=sign,score=s,x=x),f)
                    return bestnext
            print('Step',step,'feasible neighbors',feasible,'best',bestnext[0],
                  'LPs',len(self.cache),'seconds',time.time()-start,flush=True)
            if bestnext[0]>best[0]+1e-9:
                best=bestnext
            if bestnext[0]<=score+1e-9:break
            score,p,point=bestnext
        with open('/work/region_lp_best.pkl','wb') as f:
            pickle.dump(dict(pattern=best[1],sign=sign,score=best[0],x=best[2]),f)
        return best
'''
Path('/work/region_lp.py').write_text(code)
exec(compile(code,'/work/region_lp.py','exec'))
engine=RegionLP()
best=engine.climb(engine.seed(),sign=1,rounds=16)
print('Best regional result',best[0])
