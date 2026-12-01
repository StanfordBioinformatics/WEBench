# WHY: Refine only a tensor reconstruction objective, with a PSD metric derived
# from downstream classifier weight products.
from pathlib import Path
import sys, importlib, time
sys.path.insert(0,"/work")
p=Path("/work/pair_design.py")
s=p.read_text()
s=s.replace('def signed_pair_fit(out="/work/pair_factor.npz",rank=24,iterations=800,seed=0):',
'''def signed_pair_fit(out="/work/pair_factor.npz",rank=24,iterations=800,seed=0,
                    warm=None, output_metric=None):''')
s=s.replace('    cross=np.einsum("oik,uk->oiu",T,Gts)',
'''    Ometric=np.diag(imp) if output_metric is None else np.load(output_metric)["output_metric"]
    Ometric=Ometric*(96/np.trace(Ometric))
    cross=np.einsum("oik,uk->oiu",T,Gts)''')
s=s.replace('    target_energy=np.einsum("oik,ij,kl,ojl,o->",T,C,Gs,T,imp,optimize=True)',
'''    target_energy=np.einsum("aik,ij,kl,bjl,ab->",T,C,Gs,T,Ometric,optimize=True)''')
s=s.replace('    if seed:\n        rng=np.random.default_rng(seed)',
'''    if warm is not None:
        init=np.load(warm)
        D2,P2,D3,P3=[init[k].copy() for k in ["d2","p2","d3","p3"]]
    if seed:
        rng=np.random.default_rng(seed)''')
start=s.index('        grad=(VC@Qt-')
end=s.index('        E=(2*grad/target_energy)',start)
s=s[:start]+'''        crossC=np.einsum("oiu,ij->oju",cross,C,optimize=True)
        residual=VC@Qt-crossC
        grad=np.einsum("ab,biu->aiu",Ometric,residual,optimize=True)
        OV=np.einsum("ab,biu->aiu",Ometric,V,optimize=True)
        value=(np.sum(OV*(VC@Qt))-2*np.sum(OV*crossC)+target_energy)/target_energy
'''+s[end:]
s=s.replace('initial_loss=initial,final_loss=result.fun)',
            'initial_loss=initial,final_loss=result.fun,output_metric=Ometric)')
p.write_text(s)
import pair_design
importlib.reload(pair_design)
t=time.time()
pair_design.signed_pair_fit(out="/work/pair_factor_margin.npz",iterations=1400,
                           warm="/work/pair_factor.npz",
                           output_metric="/work/pair_candidate_design.npz")
print("Coefficient refinement seconds:",round(time.time()-t,2))
