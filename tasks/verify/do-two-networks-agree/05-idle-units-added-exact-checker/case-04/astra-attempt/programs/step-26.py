# WHY: Perform activation-region verification using LP/MILP optima and solver-returned constraint slacks, without forward network evaluation.
from pathlib import Path
code=r'''
import numpy as np,pickle,time
import scipy.optimize._highspy._core as h

def explore(sign=1,steps=25,budget=240,startfile=None):
    g=pickle.load(open("/work/global_strong.pkl","rb"))
    m=pickle.load(open("/work/milp_model.pkl","rb"))
    A=g["A"].tocsc();nr,nc=A.shape;N=m["N"]
    flags=g["flags"];allflags=np.array(list(flags.values()),dtype=int)
    inverse={f:r for r,f in flags.items()}
    lowrows={};p=0
    for r in range(len(m["U"])):
        lowrows[r]=p
        p+=1+(2 if r in flags else (1 if m["L"][r]>=0 else 0))
    mates={}
    for pair in m["delta2"]+m["delta3"]:
        a,b=pair[0]-16,pair[1]-16
        if a in flags and b in flags:
            mates.setdefault(flags[a],set()).add(flags[b])
            mates.setdefault(flags[b],set()).add(flags[a])
    base=h.HighsLp()
    base.num_col_=nc;base.num_row_=nr
    base.col_cost_=-sign*g["out"];base.offset_=-sign*g["const"]
    base.row_lower_=np.full(nr,-np.inf);base.row_upper_=g["rhs"]
    mat=h.HighsSparseMatrix();mat.num_col_=nc;mat.num_row_=nr;mat.format_=h.MatrixFormat.kColwise
    mat.start_=A.indptr.astype(np.int32);mat.index_=A.indices.astype(np.int32);mat.value_=A.data
    base.a_matrix_=mat
    warm=g["warm"].copy() if startfile is None else np.load(startfile).copy()
    def solve(free,warm,limit,integer):
        lo=g["lb"].copy();up=g["ub"].copy()
        for f in allflags:
            if f not in free:lo[f]=up[f]=np.rint(warm[f])
        base.col_lower_=lo;base.col_upper_=up
        base.integrality_=[h.HighsVarType.kInteger if integer and (i in free) else h.HighsVarType.kContinuous for i in range(nc)]
        solver=h._Highs()
        for k,v in {"threads":2,"time_limit":limit,"mip_rel_gap":.0001,"objective_target":-1.02,
                    "mip_feasibility_tolerance":1e-8,"primal_feasibility_tolerance":1e-8,
                    "output_flag":False}.items():solver.setOptionValue(k,v)
        solver.passModel(base)
        start=h.HighsSolution();start.col_value=warm;start.value_valid=True;solver.setSolution(start)
        solver.run()
        sol=solver.getSolution();info=solver.getInfo()
        if not sol.value_valid:return None,None,None,solver.getModelStatus()
        return np.array(sol.col_value),np.array(sol.row_value),info,solver.getModelStatus()
    tic=time.time();best=-np.inf;stale=0
    for iteration in range(steps):
        if time.time()-tic>budget:break
        point,rows,info,status=solve(set(),warm,10.,False)
        if point is None:print("fixed region failure",status,flush=True);break
        val=-info.objective_function_value
        if val>best:best=val;warm=point
        if val>1.01:
            np.save("/work/region_witness.npy",point[:16][None,:]);np.save("/work/region_primal.npy",point)
            print("WITNESS fixed-region",sign,val,flush=True);return True
        scores={}
        for r,f in flags.items():
            if np.rint(point[f])==1:score=abs(point[16+r])
            else:score=abs(g["rhs"][lowrows[r]]-rows[lowrows[r]])
            scores[f]=score
        free={f for f,s in scores.items() if s<1e-7}
        if stale:
            count=min(16+16*stale,80)
            free.update(sorted(scores,key=scores.get)[:count])
        for f in list(free):free.update(mates.get(f,set()))
        if not free:print("no phase boundaries",flush=True);break
        solution,_,info,status=solve(free,point,min(25.,max(2.,budget-(time.time()-tic))),True)
        if solution is None:
            print("subproblem failure",status,flush=True);stale+=1;continue
        value=-info.objective_function_value
        print("step",iteration,"sign",sign,"free",len(free),"region bound",val,
              "subproblem",value,"status",status,"seconds",round(time.time()-tic,2),flush=True)
        if value>best+1e-6:
            best=value;warm=solution;stale=0
        else:
            warm=solution if value>=best-1e-5 else point
            stale+=1
        np.save(f"/work/explore_{sign}_primal.npy",warm)
        if value>1.01:
            np.save("/work/region_witness.npy",solution[:16][None,:]);np.save("/work/region_primal.npy",solution)
            print("WITNESS",sign,value,flush=True);return True
        if stale>4:break
    print("finished",sign,"best solver discrepancy",best,"seconds",time.time()-tic,flush=True)
    return False
'''
Path("/work/region_explore.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from region_explore import explore
explore(1,steps=30,budget=240)
