"""Smoke tests for utils.ml.train_model and the reproducibility helpers (CPU only)."""

import matplotlib

matplotlib.use('Agg')

import pytest
import torch

import utils
from utils.ml import get_device, set_seed, train_model


def _regression_data(n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=g)
    y = (x ** 2).sum(dim=1, keepdim=True)
    return x, y


def _loaders(batch_size=32):
    x, y = _regression_data()
    train = torch.utils.data.TensorDataset(x[:192], y[:192])
    val = torch.utils.data.TensorDataset(x[192:], y[192:])
    return (torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True),
            torch.utils.data.DataLoader(val, batch_size=batch_size))


def _mlp():
    return torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))


def test_returns_model_by_default_and_loss_decreases():
    set_seed(0)
    train_dl, val_dl = _loaders()
    model = _mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    out, history = train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, val_loader=val_dl,
                               num_epochs=15, device='cpu', verbose=False, return_history=True)
    assert out is model
    assert len(history['train_loss']) == 15
    assert len(history['val_loss']) == 15
    assert history['train_loss'][-1] < history['train_loss'][0]
    assert history['best_epoch'] is not None

    # Legacy behaviour: only the model is returned
    out = train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, num_epochs=1,
                      device='cpu', verbose=False)
    assert isinstance(out, torch.nn.Module)


def test_epoch_scheduler_is_stepped():
    train_dl, val_dl = _loaders()
    model = _mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    _, history = train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, val_loader=val_dl,
                             num_epochs=3, scheduler=sched, device='cpu', verbose=False, return_history=True)
    assert history['lr'] == pytest.approx([0.1, 0.05, 0.025])
    assert opt.param_groups[0]['lr'] == pytest.approx(0.0125)


def test_batch_scheduler_is_stepped_every_batch():
    train_dl, _ = _loaders(batch_size=32)  # 192 samples -> 6 batches
    model = _mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=12)
    train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, num_epochs=2,
                scheduler=sched, device='cpu', verbose=False)
    assert sched.last_epoch == 12


def test_plateau_scheduler_uses_validation_loss():
    train_dl, val_dl = _loaders()
    model = _mlp()
    # The optimiser only holds a dummy parameter, so the model never changes
    # and the validation loss plateaus from the second epoch onwards.
    dummy = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([dummy], lr=1.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0, factor=0.5)
    train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, val_loader=val_dl,
                num_epochs=4, scheduler=sched, device='cpu', verbose=False)
    assert opt.param_groups[0]['lr'] == pytest.approx(0.125)  # reduced on epochs 2, 3 and 4


def test_early_stopping_triggers_and_restores_best(tmp_path):
    train_dl, val_dl = _loaders()
    model = _mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # loss never improves after epoch 1
    save_path = tmp_path / 'best.pt'
    _, history = train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, val_loader=val_dl,
                             num_epochs=20, early_stopping=True, patience=2, save_path=str(save_path),
                             return_best_model=True, device='cpu', verbose=False, return_history=True)
    assert len(history['train_loss']) == 3  # best at epoch 1, then 2 epochs without improvement
    assert history['best_epoch'] == 1
    assert save_path.exists()


def test_tensor_inputs_metrics_grad_clip_and_amp_on_cpu():
    x, y = _regression_data()
    model = _mlp()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    mae = lambda out, tgt: (out - tgt).abs().mean().item()
    _, history = train_model(model, torch.nn.MSELoss(), opt,
                             train_inputs=x[:192], train_targets=y[:192],
                             val_inputs=x[192:], val_targets=y[192:],
                             epochs=2, grad_clip=1.0, amp='fp16', metrics={'mae': mae},
                             device='cpu', verbose=False, return_history=True)
    assert len(history['val_mae']) == 2


def test_torchmetrics_metric():
    torchmetrics = pytest.importorskip('torchmetrics')
    n = 128
    x = torch.randn(n, 4)
    y = (x[:, 0] > 0).long()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    acc = torchmetrics.classification.MulticlassAccuracy(num_classes=2)
    _, history = train_model(model, torch.nn.CrossEntropyLoss(), opt, train_loader=loader, val_loader=loader,
                             num_epochs=5, metrics={'acc': acc}, device='cpu', verbose=False,
                             return_history=True)
    assert 0.0 <= history['val_acc'][-1] <= 1.0
    assert history['val_acc'][-1] > 0.6


def test_autoencoder_batches_without_targets():
    x, _ = _regression_data()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch_size=32)
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    _, history = train_model(model, torch.nn.MSELoss(), opt, train_loader=loader, val_loader=loader,
                             num_epochs=2, device='cpu', verbose=False, return_history=True)
    assert len(history['val_loss']) == 2


def test_tensorboard_logging(tmp_path):
    pytest.importorskip('tensorboard')
    train_dl, val_dl = _loaders()
    model = _mlp()
    opt = torch.optim.Adam(model.parameters())
    train_model(model, torch.nn.MSELoss(), opt, train_loader=train_dl, val_loader=val_dl, num_epochs=1,
                tb_log_dir=tmp_path / 'runs', device='cpu', verbose=False)
    assert any((tmp_path / 'runs').iterdir())


def test_set_seed_is_reproducible():
    g1 = set_seed(123)
    a = torch.randn(3)
    p1 = torch.randperm(10, generator=g1)
    g2 = set_seed(123)
    b = torch.randn(3)
    p2 = torch.randperm(10, generator=g2)
    assert torch.equal(a, b)
    assert torch.equal(p1, p2)


def test_get_device_and_top_level_exports():
    assert isinstance(get_device(verbose=False), torch.device)
    for name in ('show_solution', 'catch_up', 'set_seed', 'get_device', 'ExerciseChecker', 'QuizManager'):
        assert hasattr(utils, name)
    assert hasattr(utils.ml, 'train_model')
    assert hasattr(utils.data, 'download_dataset')


@pytest.mark.parametrize('native, expected', [(False, torch.float16), (True, torch.bfloat16)])
def test_amp_uses_bfloat16_only_with_hardware_support(monkeypatch, native, expected):
    from utils.ml.training import _resolve_amp
    # A T4 reports bfloat16 support only when emulation is counted.
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda including_emulation=True: native or including_emulation)
    assert _resolve_amp(True, 'cuda', verbose=False) == expected
    assert _resolve_amp('bf16', 'cuda', verbose=False) == expected
    assert _resolve_amp('fp16', 'cuda', verbose=False) == torch.float16
