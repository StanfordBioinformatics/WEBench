# WHY: Reconstruct an existing MILP witness algebraically and strengthen the global MILP with valid paired-ReLU constraints.
from pathlib import Path
p=Path("/work/cell_solver.py")
s=p.read_text().replace('def verify_cell(seedid=0,mask=0,limit=90,target=1.25):',
                       'def verify_cell(seedid=0,mask=0,limit=90,target=1.25,build_only=False):')
s=s.replace('    filename=f"/work/cell_{seedid}_{mask}.pkl"',
'''    sources=np.full(sum(ns),-1,dtype=int)
    sources[:nr1]=np.where(phase,-2,-1)
    for r in range(nr1,nr2):
        sources[r]=fmap[16+r] if 16+r in fmap else (-2 if L2[r-nr1]>=0 else -1)
    for r in range(nr2,sum(ns)):
        sources[r]=fmap[16+r] if 16+r in fmap else (-2 if L3[r-nr2]>=0 else -1)
    saved.update(R=R,phase_sources=sources)
    filename=f"/work/cell_{seedid}_{mask}.pkl"''')
s=s.replace('    for sign in sorted((1,-1)', '    if build_only:return {"file":filename}\n    for sign in sorted((1,-1)')
p.write_text(s)
import sys,pickle,numpy as np,warnings
from scipy import sparse
warnings.filterwarnings("ignore",message="Unrecognized options detected")
sys.path.insert(0,"/work")
from cell_solver import verify_cell
verify_cell(0,0,build_only=True)
cell=pickle.load(open("/work/cell_0_0.pkl","rb"))
records=pickle.load(open("/work/cell_opt_records.pkl","rb"))
oldsol=records[0][2].x
g=pickle.load(open("/work/milp_ready.pkl","rb"))
m=pickle.load(open("/work/milp_model.pkl","rb"))
nv=len(g["out"]);N=m["N"]
warm=np.zeros(nv)
warm[:N]=cell["R"][:,0]+cell["R"][:,1:]@oldsol[:cell["R"].shape[1]-1]
for r,f in g["flags"].items():
    source=cell["phase_sources"][r]
    warm[f]=oldsol[source] if source>=0 else (1 if source==-2 else 0)
extra=[];rhs=[]
def phase_expr(r):
    v=np.zeros(1+nv)
    if r in g["flags"]:v[1+g["flags"][r]]=1
    else:v[0]=1 if m["L"][r]>=0 else 0
    return v
for layer,pairs in [(2,m["delta2"]),(3,m["delta3"])]:
    for pair in pairs:
        ca,cb,k=pair[:3];ra=ca-16;rb=cb-16
        pre=np.zeros(1+nv)
        pre[0]=m["b"][ra]-k*m["b"][rb]
        pre[1:1+N]=m["E"][ra]-k*m["E"][rb]
        if layer==2:
            ld=0.
            ud=float(pre[1:1+N]@np.r_[np.ones(16),m["U"]])+pre[0]+1e-9
        else:ld,ud=pair[3:5]
        ld=min(ld,0.);ud=max(ud,0.)
        out=np.zeros(1+nv);out[1+ca]=1;out[1+cb]=-k
        pa=phase_expr(ra);pb=phase_expr(rb)
        cuts=[out-ud*pa,-out+ld*pb,out-pre-ld*pa,-out+pre+ud*pb]
        cuts[2][0]+=ld;cuts[3][0]-=ud
        for cut in cuts:extra.append(cut[1:]);rhs.append(-cut[0])
g["A"]=sparse.vstack([g["A"],sparse.csc_matrix(np.array(extra))],format="csc")
g["rhs"]=np.r_[g["rhs"],rhs]
print("global strengthened dimensions",g["A"].shape,"nnz",g["A"].nnz)
print("warm-start constraint violation",max(0,float(np.max(g["A"]@warm-g["rhs"]))))
print("warm-start bound violation",max(0,float(np.max(g["lb"]-warm)),float(np.max(warm-g["ub"]))))
g["warm"]=warm
pickle.dump(g,open("/work/global_strong.pkl","wb"))
