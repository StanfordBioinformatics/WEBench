# WHY: Add explicitly stated trace-contraction penalties to the weight-only decomposition.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
p=open("/work/pooled_compress.py").read()
old="total=energies.sum()\n"
new=r'''
# (original tensor order, remaining rank after contraction, penalty weight)
trace_terms=[(2,0,.5),(3,1,.5),(4,2,.25),(4,0,.125)]
trace_energy=np.array([
    weight*np.sum((OM.T@OM)*np.outer(cs[:,order-1],cs[:,order-1])*Css[-1]**rank)
    for order,rank,weight in trace_terms])
total=energies.sum()+trace_energy.sum()
'''
assert old in p
p=p.replace(old,new)
old="    chol=cho_factor(Kcc+ridge*np.eye(k),lower=True)"
new=r'''
    for order,rank,weight in trace_terms:
        ac=np.outer(cs[:,order-1],cc[:,order-1])
        aa=np.outer(cc[:,order-1],cc[:,order-1])
        sc=Csc[-1]**rank; qq=Ccc[-1]**rank
        Ksc+=weight*ac*sc; Kcc+=weight*aa*qq
        if rank:
            dCsc[-1]+=(weight/hw[-1])*rank*ac*Csc[-1]**(rank-1)
            dCcc[-1]+=(weight/hw[-1])*rank*aa*Ccc[-1]**(rank-1)
        dtsc[-1]+=(weight/hw[-1])*np.outer(cs[:,order-1],dc[:,order-1])*sc
        dtcc[-1]+=(weight/hw[-1])*np.outer(dc[:,order-1],cc[:,order-1])*qq
    chol=cho_factor(Kcc+ridge*np.eye(k),lower=True)'''
assert old in p
p=p.replace(old,new)
old="        return dict(q=q,t=t,A=O@R,R=R,loss=loss,"
new=r'''
        tr=[]
        for ix,(order,rank,weight) in enumerate(trace_terms):
            val=trace_energy[ix]/weight
            val+=np.sum(AA*np.outer(cc[:,order-1],cc[:,order-1])*Ccc[-1]**rank)
            val-=2*np.sum(SA*np.outer(cs[:,order-1],cc[:,order-1])*Csc[-1]**rank)
            tr.append(val)
        return dict(q=q,t=t,A=O@R,R=R,loss=loss,trace_residuals=np.array(tr),'''
assert old in p
p=p.replace(old,new)
p=p.replace('info=save(r.x,"pooled_"+name)','info=save(r.x,"trace_"+name)')
p=p.replace('print("Threshold quantiles",', 'print("Trace residuals",info["trace_residuals"])\n    print("Threshold quantiles",')
open("/work/trace_compress.py","w").write(p)
import subprocess,sys
r=subprocess.run([sys.executable,"/work/trace_compress.py","pooled_tensor_16","600"],
                 capture_output=True,text=True,timeout=600)
print(r.stdout); print(r.stderr); print("Return code",r.returncode)
