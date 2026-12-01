# WHY: Penalize cancellation in positive weight factorizations by augmenting weight embeddings with their norms, then rebuild without behavior measurements.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import shutil
shutil.copy('/work/answer.npz','/work/candidate_unconstrained.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_unconstrained.npz')
p='/work/build_candidate.py'
s=open(p).read()
old='''    # All rows here are weight embeddings, not example activations.
    gram=bases@bases.T'''
new='''    # All rows here are weight embeddings, not example activations.
    original_source=source.copy()
    original_bases=bases.copy()
    source_norm=np.linalg.norm(source,axis=1)
    base_norm=np.linalg.norm(bases,axis=1)
    source=np.c_[source,1.5*source_norm]
    bases=np.c_[bases,1.5*base_norm]
    gram=bases@bases.T'''
assert old in s
s=s.replace(old,new)
old2='''    audit[label+'_index']=selected'''
new2='''    raw_error=original_source-coef@original_bases[selected]
    raw_relative=np.sum(importance[:,None]*raw_error**2)/np.sum(importance[:,None]*original_source**2)
    budget=(coef@base_norm[selected])/np.maximum(source_norm,1e-12)
    print(label,"unlifted error",round(float(raw_relative),5),
          "positive norm budget",np.round(np.quantile(budget,[0,.25,.5,.75,1]),3))
    audit[label+'_raw_weight_error']=np.array(raw_relative)
    audit[label+'_norm_budget']=budget
    audit[label+'_index']=selected'''
assert old2 in s
s=s.replace(old2,new2)
open(p,'w').write(s)
exec(compile(s,p,'exec'))
