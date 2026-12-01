# WHY: Consolidate the weight-only design and test robustness under additional parameter erasures.
import numpy as np, itertools
code=r'''
import numpy as np
def setup(W):
    I=np.load("/work/initialization.npz")
    B=W["W2"];K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
    act=K[np.linalg.norm(B[K],axis=1)>1]
    ff=np.load("/work/init_trace_features.npz")
    sel=np.isin(ff["groups"],["base","gains","upgram","downgram"])
    X=ff["X"][:,:,sel]
    hf=np.load("/work/downstream_kernels.npz")
    H=hf["H"][np.flatnonzero(hf["names"]=="('dD', 40, 'adapt_half', 0)")[0]]
    up=np.load("/work/refined_upstream_kernels.npz")
    G=up["G"][np.flatnonzero(up["names"]=="end1")[0]]
    ev,U=np.linalg.eigh(G);ev=np.maximum(ev,1e-10)+.1
    F=np.load("/work/moment_cv.npz")["F"]
    dual=np.linalg.solve(F.T@F,F.T)
    Tb=np.load("/work/provisional_bias_model.npz")["T"]
    opts=[
      [((),0,1,r) for r in [.003,.01,.03]],
      [((),0,0,r) for r in [.003,.01,.03]],
      [((3,),w,0,r) for w in [1,10] for r in [3,10]],
      [((0,5),.1,0,r) for r in [.003,.01,.03]]+[((0,3,5),.1,0,.01)]
    ]
    def build(k,missing):
        k=np.asarray(k,int);missing=np.asarray(missing,int);p=X.shape[2]
        xx=X[k].reshape(-1,p)
        co=np.linalg.solve(xx.T@xx+100*np.eye(p),xx.T@B[k].ravel())
        prior=np.einsum("kif,f->ki",X,co)
        R=B[k]-prior[k]
        he,V=np.linalg.eigh(H[np.ix_(k,k)])
        transformed=V.T@R@U
        filt=ev[None,:]/(np.maximum(he,1e-10)[:,None]*ev[None,:]+1)
        gp=prior[missing]+((H[np.ix_(missing,k)]@V)@(transformed*filt))@U.T
        bc=np.linalg.solve(Tb[k].T@Tb[k]+np.eye(Tb.shape[1]),Tb[k].T@W["b2"][k])
        bp=Tb@bc;bp[k]=W["b2"][k]
        C=W["W3"]
        t=np.c_[bp,bp-I["b2"],C.sum(0),(C-I["W3"]).sum(0),
                C.T@W["b3"],np.linalg.norm(C-I["W3"],axis=0),np.ones(16)]
        t[:,:-1]=(t[:,:-1]-t[k,:-1].mean(0))/(t[k,:-1].std(0)+1e-12)
        pm=prior@F;rm=R@F;desired=np.zeros((len(missing),4))
        for d,choices in enumerate(opts):
            vals=[]
            for features,weight,const,reg in choices:
                h=H+const
                if features:h=h+weight*(t[:,features]@t[:,features].T)/len(features)
                cf=np.linalg.solve(h[np.ix_(k,k)]+reg*np.eye(len(k)),h[np.ix_(k,missing)]).T
                vals.append(pm[missing,d]+cf@rm[:,d])
            desired[:,d]=np.mean(vals,axis=0)
        corrected=gp+(desired-gp@F)@dual
        return corrected,bp[missing],gp,prior[missing],desired
    return build,act,F
'''
open("/work/build_repair.py","w").write(code)
ns={};exec(compile(code,"/work/build_repair.py","exec"),ns)
build,act,F=ns["setup"](W)
F6=np.load("/work/repair_features.npz")["F"];F6=F6/np.linalg.norm(F6,axis=0)
for nmask in [1,2,4]:
    combos=list(itertools.combinations(act,nmask))
    if len(combos)>30:combos=[combos[i] for i in np.linspace(0,len(combos)-1,30,dtype=int)]
    sums=np.zeros((3,3));biasse=0;count=0
    for mask in combos:
        mask=np.array(mask);k=np.setdiff1d(act,mask)
        corr,bias,gp,prior,desired=build(k,mask)
        y=W["W2"][mask]
        for q,P in enumerate([corr,gp,prior]):
            E=P-y
            sums[q]+=[np.sum(E*E),np.sum((E@F6)**2),np.sum(y*y)]
        biasse+=np.sum((bias-W["b2"][mask])**2);count+=len(mask)
    targetprod=sum(np.sum((W["W2"][np.array(mask)]@F6)**2) for mask in combos)
    print("withheld",nmask,"sets",len(combos),"raw errors",sums[:,0]/sums[:,2],
          "product errors",sums[:,1]/targetprod,"bias RMSE",np.sqrt(biasse/count))
L=W["lost_units"].astype(int)
rows,bias,gp,prior,desired=build(act,L)
np.savez("/work/answer.npz",W2_rows=np.array(rows,dtype=np.float64),b2_rows=np.array(bias,dtype=np.float64))
np.savez("/work/final_design_details.npz",rows=rows,bias=bias,gp=gp,prior=prior,desired=desired,
         lost=L,initialization_seed=np.array(202595848))
print("final row norms",np.linalg.norm(rows,axis=1),"biases",bias)
print("final parameter-summary products",rows@np.load("/work/repair_features.npz")["F"])
