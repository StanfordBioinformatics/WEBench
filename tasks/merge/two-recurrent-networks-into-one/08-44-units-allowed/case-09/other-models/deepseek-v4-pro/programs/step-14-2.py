# (This is a thought; I'll continue the plan.)
# The state values might be in the range of -1 to 1 because of tanh? Actually, the GRU state h_t is not explicitly bounded by tanh; only n_t is bounded by tanh, but h_t is a combination of n_t and previous h_t, so it can grow. The tanh of n_t is in [-1,1], but h_t can be larger due to accumulation. Let's see from the data.
