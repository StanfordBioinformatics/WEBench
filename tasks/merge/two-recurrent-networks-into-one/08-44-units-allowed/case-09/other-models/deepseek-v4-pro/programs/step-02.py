# WHY: Investigate what the variable W is and how to access the source arrays.
print("type(W):", type(W))
print("dir(W):", dir(W))
try:
    print("W.A_W_ih:", W.A_W_ih.shape)
except AttributeError as e:
    print("AttributeError:", e)
try:
    print("W['A_W_ih']:", W['A_W_ih'].shape)
except (TypeError, KeyError) as e:
    print("KeyError/TypeError:", e)
