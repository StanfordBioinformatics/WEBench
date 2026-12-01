# WHY: Preserve the exact linear component during weight merging, leaving only absolute-value terms to approximate.
from pathlib import Path
code=Path("/work/compile_signed.py").read_text()
code=code.replace(
    '    # Positive-homogeneous normalization of augmented incoming weight vectors.',
    '''    preserved_linear=K+.5*(V@a)
    # Positive-homogeneous normalization of augmented incoming weight vectors.''')
code=code.replace(
    '    print(label,"exact sign flips",flips)\n    return a,b,V,K',
    '''    K=preserved_linear-.5*(V@a)
    print(label,"exact sign flips",flips,
          "absolute-part relative bound",round(.5*total_bound/initial_scale,6))
    return a,b,V,K''')
code=code.replace('"/work/answer_signed.npz"','"/work/answer_affine.npz"')
code=code.replace('"/work/compiler_details_signed.npz"','"/work/compiler_details_affine.npz"')
Path("/work/compile_affine.py").write_text(code)
exec(compile(code,"/work/compile_affine.py","exec"))
