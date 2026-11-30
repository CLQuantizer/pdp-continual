"""Compare checkpoint values independently of pickle's object memoization."""
from collections import deque
import numpy as np
import torch


def equal_values(a, b, seen=None, path='state'):
    # Independent executions accumulate different diagnostic wall clocks.
    # These are never read by the policy, banks, world or stores.
    if path in ("state[state][life].__state__[learn_s]", "state[state][life].__state__[score_s]"):
        return
    if seen is None:
        seen = {}
    assert type(a) is type(b), (path, type(a), type(b))
    pair = (id(a), id(b))
    if pair in seen:
        return
    seen[pair] = (a, b)
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and a.requires_grad == b.requires_grad, path
        assert torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, np.random.Generator):
        equal_values(a.bit_generator.state, b.bit_generator.state, seen, path + '.rng_state')
    elif isinstance(a, dict):
        assert len(a) == len(b), path
        for i, ((ka, va), (kb, vb)) in enumerate(zip(a.items(), b.items())):
            equal_values(ka, kb, seen, path + f'.key{i}')
            equal_values(va, vb, seen, path + f'[{ka if isinstance(ka, str) else i}]')
    elif isinstance(a, (list, tuple, deque)):
        assert len(a) == len(b), path
        if isinstance(a, deque):
            assert a.maxlen == b.maxlen, path
        for i, (x, y) in enumerate(zip(a, b)):
            equal_values(x, y, seen, path + f'[{i}]')
    elif isinstance(a, (str, bytes, int, float, complex, bool, type(None), set, frozenset, np.generic)):
        assert a == b, path
    elif isinstance(a, type):
        assert a is b, path
    elif hasattr(a, '__getstate__') and a.__getstate__() is not None:
        # Optimizers expose defaults, ordered parameter groups and moment state;
        # modules expose parameters and buffers. Transient .grad is overwritten
        # by zero_grad at the next own-loss calculation, as in BankCortex.
        equal_values(a.__getstate__(), b.__getstate__(), seen, path + '.__state__')
    elif hasattr(a, '__dict__'):
        equal_values(vars(a), vars(b), seen, path + '.__dict__')
    else:
        assert a == b, path

