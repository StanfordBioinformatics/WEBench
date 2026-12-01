# WHY: Rule out silent deletion sets using exact symbolic kink identities on a certified full-dimensional activation polyhedron.
import numpy as np,itertools,sys
sys.path.insert(0,"/work")
from region_tools import *
code=r'''
import numpy as np,itertools
w=np.load("/work/weights.npz")
FP=np.array(list(itertools.combinations(range(192),2)),dtype=int)
SP=FP.copy()
C=np.rint(w["W2"]*128).astype(np.int64)
A1=np.rint(np.column_stack([w["W1"],w["b1"]])*64).astype(np.int64)
a=np.rint(w["W3"].ravel()*16).astype(np.int64)
def init_state():
    return dict(fp=np.ones(len(FP),bool),sp=np.ones(len(SP),bool),
                mixed=np.ones(192,bool),active1=np.zeros(192,bool),active2=np.zeros(192,bool),
                fcert=np.full((len(FP),2),-1,int),mcert=np.full((192,2),-1,int),
                scert=np.full(len(SP),-1,int))
def process_cell(cell,state,idx,maxhinges=8):
    G=np.rint(cell["G"]*8192).astype(np.int64)
    assert np.array_equal(G/8192,cell["G"])
    H=A1*cell["act"][:,None]
    state["active1"]|=cell["act"]
    pos=cell["U"]>1e-6
    state["active2"]|=pos
    pp=SP[state["sp"]]
    affine=a[pp[:,0],None]*G[pp[:,0]]+a[pp[:,1],None]*G[pp[:,1]]
    reject=(pos[pp[:,0]]|pos[pp[:,1]]) & (
        np.any(affine!=0,axis=1)|(a[pp[:,0]]*a[pp[:,1]]>0))
    ids=np.flatnonzero(state["sp"])[reject]
    state["sp"][ids]=False;state["scert"][ids]=idx
    cross=np.flatnonzero((cell["L"]<-1e-6)&(cell["U"]>1e-6))
    cross=sorted(cross,key=lambda j:-min(-cell["L"][j],cell["U"][j]))
    used=[]
    for r in cross:
        g=G[r]; p=int(np.argmax(np.abs(g)))
        R=G*g[p]-G[:,p,None]*g
        if np.sum(np.all(R==0,axis=1))!=1:continue
        # D[i,k,d] is the exact change to projective determinant d,
        # at second-layer row k, from deleting first-layer unit i.
        delta=H*g[p]-H[:,p,None]*g
        D=C.T[:,:,None]*delta[:,None,:]
        ids=np.flatnonzero(state["fp"]);pp=FP[ids]
        matches=np.ones((len(pp),192),bool)
        dims=[d for d in range(13) if d!=p]
        for d in dims:
            matches &= (R[None,:,d]-D[pp[:,0],:,d]-D[pp[:,1],:,d])==0
        reject=~np.any(matches,axis=1)
        rid=ids[reject]
        state["fp"][rid]=False;state["fcert"][rid]=(idx,r)
        singles=np.flatnonzero(state["mixed"])
        matches=np.all(R[None,:,:]-D[singles]==0,axis=2)
        rejected=singles[~np.any(matches,axis=1)]
        state["mixed"][rejected]=False;state["mcert"][rejected]=(idx,r)
        used.append(int(r))
        if len(used)>=maxhinges:break
    return used
'''
open("/work/pair_cert.py","w").write(code)
from pair_cert import *
state=init_state()
cell=np.load("/work/cell0.npz")
used=process_cell(cell,state,0)
print("hinges used",used)
print("unresolved first pairs",int(state["fp"].sum()))
print("unresolved mixed first units",np.flatnonzero(state["mixed"]).tolist())
print("unresolved second pairs",int(state["sp"].sum()))
print("unresolved first pairs with an active unit",FP[state["fp"] & np.any(cell["act"][FP],axis=1)].tolist())
np.savez("/work/pair_state.npz",**state)
