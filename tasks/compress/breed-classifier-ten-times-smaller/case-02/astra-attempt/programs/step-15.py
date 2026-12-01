# WHY: Preserve original operator coefficient energies across spatial projection, using weights only.
from pathlib import Path
p=Path('/work/weight_design.py')
text=p.read_text()
text=text.replace(
    'def fit_energy_metric(K,beta,G,Q,labels,k,is_stem=False,rounds=30):',
    'def fit_energy_metric(K,beta,G,Q,labels,k,is_stem=False,rounds=30,source_energy=None):')
text=text.replace(
    '    target=np.bincount(labels,weights=np.diag(Q)*(source*source).sum(axis=1),minlength=k)\n',
    '    row_energy=(source*source).sum(axis=1) if source_energy is None else source_energy\n'
    '    target=np.bincount(labels,weights=np.diag(Q)*row_energy,minlength=k)\n')
text=text.replace(
    '    gain=np.clip(np.sqrt(target)/np.maximum(base,1e-30),.7,1.8)\n',
    '    limits=(.7,1.8) if source_energy is None else (.5,2.2)\n'
    '    gain=np.clip(np.sqrt(target)/np.maximum(base,1e-30),*limits)\n')
text=text.replace('def export_metric(groups_file,outfile):',
                  'def export_metric(groups_file,outfile,original_energy=False):')
text=text.replace(
    "    Q=np.load('/work/output_metrics.npz');groups=np.load(groups_file)\n",
    "    Q=np.load('/work/output_metrics.npz');groups=np.load(groups_file)\n"
    "    U=np.load('/work/unprojected_operators.npz') if original_energy else None\n")
text=text.replace(
    "        f=fit_energy_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0)\n",
    "        energy=None\n"
    "        if U is not None:\n"
    "            A=aggregate(U[f'K{l}'],prev,widths[l-1]) if l else U['K0']\n"
    "            A=A.reshape(A.shape[0],A.shape[1],-1)\n"
    "            energy=np.einsum('ois,st,oit->o',A,U[f'G{l}'],A,optimize=True)\n"
    "        f=fit_energy_metric(K,D[f'B{l}'],D[f'G{l}'],Q[f'Q{l}'],labels,k,l==0,source_energy=energy)\n")
p.write_text(text)
import sys,shutil
sys.path.insert(0,'/work')
from weight_design import export_metric
shutil.copyfile('/work/answer.npz','/work/projected_energy_candidate.npz')
export_metric('/work/channel_groups_positive_final.npz','/work/answer.npz',original_energy=True)
