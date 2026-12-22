"""
Checks for SE04 (AI-assisted coding for research).

Code written with an AI assistant must be *verified*, not trusted. These helpers
turn the verification step into quick, objective checks:

* ``check_dataset(cls, df)``: does an ``AirfoilDataset`` meet its specification?
* ``check_training_code(namespace, df)``: which of the six classic bugs in the
  "AI-generated" airfoil training script are still present?
* ``run_tests(namespace)``: a tiny pytest-style runner for ``test_*`` functions
  written in a notebook.
"""

from __future__ import annotations

import dis
import traceback
from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import torch

__all__ = ['check_dataset', 'check_training_code', 'run_tests']


def _report(name: str, ok: bool, hint: str = '') -> bool:
    print(f"{'✅' if ok else '❌'} {name}" + ('' if ok or not hint else f"\n   💡 {hint}"))
    return ok


# ---------------------------------------------------------------------------- dataset
def check_dataset(cls, df) -> bool:
    """Check an ``AirfoilDataset(df)`` implementation against the SE04 specification.

    Spec: a ``torch.utils.data.Dataset`` whose length is the number of rows and
    whose item ``i`` is ``(x, y)``: ``x`` the five inputs of row ``i`` as a float32
    tensor of shape ``(5,)``, ``y`` the ``spl_db`` value as a float32 tensor of shape ``(1,)``.
    """
    results = []
    try:
        ds = cls(df)
    except Exception as exc:
        return _report('Dataset can be created', False, f'{type(exc).__name__}: {exc}')
    results.append(_report('is a torch Dataset', isinstance(ds, torch.utils.data.Dataset),
                           'Subclass torch.utils.data.Dataset'))
    try:
        results.append(_report('len(ds) == number of rows', len(ds) == len(df), 'Return len(df) from __len__'))
        x, y = ds[7]
        results.append(_report('x has shape (5,) and dtype float32',
                               isinstance(x, torch.Tensor) and x.shape == (5,) and x.dtype == torch.float32,
                               'torch.tensor(row of the 5 input columns, dtype=torch.float32)'))
        results.append(_report('y has shape (1,) and dtype float32',
                               isinstance(y, torch.Tensor) and y.shape == (1,) and y.dtype == torch.float32,
                               'Wrap the target in a list: torch.tensor([value], dtype=torch.float32)'))
        expected_x = df.iloc[7, :5].to_numpy(dtype=np.float32)
        expected_y = np.float32(df['spl_db'].iloc[7])
        results.append(_report('item 7 holds the values of row 7',
                               np.allclose(x.numpy(), expected_x) and np.isclose(y.item(), expected_y),
                               'Index rows with df.iloc[idx]; inputs are the first five columns'))
        loader = torch.utils.data.DataLoader(ds, batch_size=16)
        xb, yb = next(iter(loader))
        results.append(_report('batches have shape (16, 5) and (16, 1)', xb.shape == (16, 5) and yb.shape == (16, 1)))
    except Exception as exc:
        results.append(_report('items can be read', False, f'{type(exc).__name__}: {exc}'))
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return all(results)


# ---------------------------------------------------------------------------- training script
def _loop_call_order(fn: Callable) -> Tuple[Dict[str, int], bool]:
    """Order in which ``fn`` calls zero_grad/backward/step *inside* a loop.

    Reads the compiled bytecode so it works for functions defined in notebooks,
    scripts or ``exec`` alike, and ensures ``zero_grad`` placed *before* the
    training loop does not falsely pass.
    """
    insns = list(dis.get_instructions(fn))
    loop_starts = [i for i, ins in enumerate(insns) if ins.opname == 'FOR_ITER']
    loop_ends = [i for i, ins in enumerate(insns) if ins.opname.startswith('JUMP_BACKWARD')]
    has_loop = bool(loop_starts and loop_ends)
    lo = loop_starts[0] if loop_starts else -1
    hi = loop_ends[-1] if loop_ends else len(insns)

    order = {}
    for i, ins in enumerate(insns):
        if lo < i < hi and ins.opname in ('LOAD_ATTR', 'LOAD_METHOD') and ins.argval in ('zero_grad', 'backward', 'step'):
            order.setdefault(ins.argval, i)
    return order, has_loop


#: Functions of the script that each bug check calls.
_NEEDED = {1: ('prepare_data',), 2: ('prepare_data',), 3: ('train',), 4: ('train',), 5: ('make_model', 'predict'),
           6: ('prepare_data', 'make_model', 'train', 'predict', 'run_experiment')}


def check_training_code(namespace: dict, df, bugs: Sequence[int] = (1, 2, 3, 4, 5, 6)) -> bool:
    """Look for six classic bugs in the SE04 airfoil training script.

    ``namespace`` is ``globals()`` of the notebook. It must define the functions of
    the script that belong to the chosen ``bugs``: 1 and 2 are in ``prepare_data``,
    3 and 4 in ``train``, 5 in ``predict`` and 6 in ``run_experiment``.
    """
    needed = dict.fromkeys(name for bug in bugs for name in _NEEDED[bug])
    missing = [n for n in needed if n not in namespace]
    if missing:
        return _report('script defines all functions', False, f'missing: {missing}')

    results = []
    torch.manual_seed(0)

    if {1, 2, 6} & set(bugs):
        X_tr, y_tr, X_te, y_te, scaler = namespace['prepare_data'](df)

    if 1 in bugs:
        full_mean = df.iloc[:, :5].to_numpy().mean(axis=0)
        results.append(_report('1. no data leakage: the scaler is fitted on the training split only',
                               not np.allclose(scaler.mean_, full_mean),
                               'StandardScaler().fit(...) must only see X_train, never all of X'))
    if 2 in bugs:
        results.append(_report('2. targets have shape (N, 1), matching the model output',
                               y_tr.ndim == 2 and y_tr.shape[1] == 1,
                               f'y has shape {tuple(y_tr.shape)}, the model output has shape ({len(y_tr)}, 1). MSELoss '
                               'then compares every prediction with every target. Use df[["spl_db"]] (double brackets)'))

    if {3, 4} & set(bugs):                         # order of the optimisation steps in train()
        order, has_loop = _loop_call_order(namespace['train'])
    if 3 in bugs:
        results.append(_report('3. gradients are reset every iteration (optimizer.zero_grad())',
                               has_loop and 'zero_grad' in order,
                               'Without zero_grad(), PyTorch ADDS the new gradients to the old ones every step'))
    if 4 in bugs:
        sequence_ok = all(k in order for k in ('backward', 'step')) and order['backward'] < order['step'] and \
            ('zero_grad' not in order or order['zero_grad'] < order['backward'])
        results.append(_report('4. loss.backward() comes before optimizer.step()', sequence_ok,
                               'step() uses the gradients computed by backward(): compute them first'))

    if 5 in bugs:                                  # evaluation mode in predict()
        model = namespace['make_model']()
        has_dropout = any(isinstance(m, torch.nn.Dropout) for m in model.modules())
        model.train()
        x = torch.randn(64, 5)
        p1, p2 = namespace['predict'](model, x), namespace['predict'](model, x)
        deterministic = torch.allclose(p1, p2) and not p1.requires_grad
        results.append(_report('5. predict() gives the same answer twice (model.eval(), no gradients)',
                               deterministic and has_dropout,
                               'In training mode dropout is active, so predictions change from call to call. '
                               'Call model.eval() and use torch.inference_mode()'))

    if 6 in bugs:                                  # model selection must not touch the test set
        seen = {}
        original = namespace.get('pick_lr')

        def spy(*args, **kwargs):
            seen['args'] = (*args, *kwargs.values())
            return original(*args, **kwargs) if original else 1e-3

        namespace['pick_lr'] = spy
        try:
            namespace['run_experiment'](df, epochs=5)
        except Exception as exc:                   # other bugs may crash training; the spy has already run
            print(f"   (run_experiment raised {type(exc).__name__}: {str(exc).splitlines()[0][:90]})")
        finally:
            if original is not None:
                namespace['pick_lr'] = original
            else:
                del namespace['pick_lr']
        used_test = any(isinstance(a, torch.Tensor) and a.shape == X_te.shape and torch.equal(a, X_te)
                        for a in seen.get('args', ()))
        results.append(_report('6. the learning rate is chosen on a validation split, not the test set',
                               'args' in seen and not used_test,
                               'run_experiment() passes the test set to pick_lr(). Give it X_fit, y_fit, X_val, y_val: '
                               'the test set is for the final score only'))

    print(f"\n{sum(results)}/{len(results)} bugs fixed")
    return all(results)


# ---------------------------------------------------------------------------- tests
def run_tests(namespace: dict, prefix: str = 'test_') -> Tuple[int, int]:
    """Run every function called ``test_*`` in ``namespace`` (e.g. ``globals()``)."""
    tests = {name: fn for name, fn in namespace.items() if name.startswith(prefix) and callable(fn)}
    passed = 0
    for name, fn in tests.items():
        try:
            fn()
            print(f'✅ {name}')
            passed += 1
        except AssertionError as exc:
            print(f'❌ {name}: assertion failed {exc}')
        except Exception as exc:
            line = traceback.extract_tb(exc.__traceback__)[-1]
            print(f'💥 {name}: {type(exc).__name__}: {exc} (line {line.lineno})')
    print(f'\n{passed}/{len(tests)} tests passed')
    return passed, len(tests) - passed
