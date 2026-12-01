# WHY: examine W dictionary
for k, v in W.items():
    if hasattr(v, 'shape'):
        print(k, v.shape, v.dtype)
    else:
        print(k, type(v), v)
