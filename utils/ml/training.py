"""
Training utilities for the UoM Deep Learning Workshop.

``train_model`` packages the training loop that participants write by hand in
SE03 so that later sessions can focus on data and architectures. It follows
current PyTorch practice:

* ``model.train()`` / ``model.eval()`` switching and ``torch.inference_mode``
  for validation
* optional learning-rate schedulers (per-epoch, per-batch or plateau based)
* optional automatic mixed precision (AMP) with gradient scaling for fp16
* optional gradient clipping and ``torch.compile``
* early stopping with in-memory tracking of the best weights
* optional validation metrics (e.g. ``torchmetrics``) and TensorBoard logging

The function keeps the keyword arguments used by the original workshop
notebooks, so existing calls continue to work unchanged.
"""

from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import torch
from tqdm.auto import tqdm

from ..plotting.plots import plot_loss

__all__ = ['train_model']

# Schedulers that are designed to be stepped after every optimiser step.
_BATCH_SCHEDULERS = (
    torch.optim.lr_scheduler.OneCycleLR,
    torch.optim.lr_scheduler.CyclicLR,
)


def _has_native_bf16() -> bool:
    """True if the GPU runs bfloat16 in hardware.

    PyTorch also reports emulated support by default, for example on the T4 GPUs
    in Colab, where float16 with a gradient scaler is the better choice.
    """
    return torch.cuda.is_bf16_supported(including_emulation=False)


def _resolve_amp(amp: Union[bool, str, None], device_type: str, verbose: bool) -> Optional[torch.dtype]:
    """Translate the ``amp`` argument into an autocast dtype (or ``None``)."""
    if not amp:
        return None
    if device_type != 'cuda':
        if verbose:
            print(f"ℹ️  Mixed precision requested but device is '{device_type}'; training in float32.")
        return None
    if amp is True or amp == 'auto':
        return torch.bfloat16 if _has_native_bf16() else torch.float16
    amp = str(amp).lower()
    if amp in ('fp16', 'float16', 'half'):
        return torch.float16
    if amp in ('bf16', 'bfloat16'):
        if not _has_native_bf16():
            if verbose:
                print("ℹ️  This GPU does not support bfloat16 in hardware; falling back to float16.")
            return torch.float16
        return torch.bfloat16
    raise ValueError(f"Unknown amp setting '{amp}'. Use None, True, 'fp16' or 'bf16'.")


def _split_batch(batch: Any):
    """Return ``(inputs, targets)`` from a batch.

    A batch containing only inputs (e.g. ``TensorDataset(X)``) is treated as an
    autoencoder batch where the target is the input itself.
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) == 1:
            return batch[0], batch[0]
        return batch[0], batch[1]
    return batch, batch


def _make_loader(inputs: torch.Tensor, targets: torch.Tensor, batch_size: int, shuffle: bool):
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimiser: torch.optim.Optimizer,
    **kwargs: Any,
):
    """
    Train a PyTorch model with the given criterion and optimiser.

    Args:
        model: PyTorch model to train.
        criterion: Loss function to optimise.
        optimiser: Optimiser to use for training.

    Keyword Args:
        train_loader: DataLoader for training data, or provide
            ``train_inputs`` and ``train_targets`` tensors instead.
        val_loader: Optional DataLoader for validation data, or provide
            ``val_inputs`` and ``val_targets`` tensors instead.
        num_epochs (int): Number of epochs (alias: ``epochs``). Default 10.
        device: Device to train on. Defaults to CUDA, then MPS, then CPU.
        batch_size (int): Batch size used when tensors are passed. Default 32.
        early_stopping (bool): Stop when the validation loss stops improving.
        patience (int): Epochs without improvement before stopping. Default 5.
        tolerance (float): Minimum decrease in validation loss that counts as
            an improvement. Default 1e-4.
        scheduler: Optional learning-rate scheduler. ``ReduceLROnPlateau`` is
            stepped with the validation loss (training loss if there is no
            validation set); ``OneCycleLR``/``CyclicLR`` are stepped every
            batch; all others every epoch.
        scheduler_step (str): Force ``'epoch'`` or ``'batch'`` stepping.
        amp: Mixed precision on CUDA: ``None``/``False`` (off), ``True``
            (bf16 if supported, otherwise fp16), ``'fp16'`` or ``'bf16'``.
        grad_clip (float): Clip the gradient norm to this value.
        compile (bool): Wrap the model with ``torch.compile``.
        metrics (dict): Validation metrics, ``{name: metric}``. Each metric is
            either a ``torchmetrics`` metric or a callable
            ``fn(outputs, targets) -> float`` averaged over batches.
        snapshot (Tensor): A small batch of inputs. After every epoch the
            model's outputs for it are kept in ``history['snapshots']``, for
            example for ``utils.plotting.replay_images``.
        tb_log_dir: Directory for TensorBoard logs.
        save_path (Path | str): Where to save the best weights.
        return_best_model (bool): Restore the best weights before returning.
        return_history (bool): Return ``(model, history)`` instead of ``model``.
        plot_loss (bool): Plot the loss curves at the end.
        verbose (bool): Show progress bars and messages. Default True.

    Returns:
        The trained model, or ``(model, history)`` if ``return_history=True``.
        ``history`` holds per-epoch ``train_loss``, ``val_loss``, ``lr``,
        ``val_<metric>`` values, ``epoch_time`` and the ``best_epoch``.
    """
    config = {
        'num_epochs': kwargs.get('num_epochs', kwargs.get('epochs', 10)),
        'device': kwargs.get('device'),
        'early_stopping': kwargs.get('early_stopping', False),
        'patience': kwargs.get('patience', 5),
        'tolerance': kwargs.get('tolerance', 1e-4),
        'save_path': kwargs.get('save_path'),
        'verbose': kwargs.get('verbose', True),
        'batch_size': kwargs.get('batch_size', 32),
        'plot_loss': kwargs.get('plot_loss', False),
        'return_best_model': kwargs.get('return_best_model', False),
        'return_history': kwargs.get('return_history', False),
        'scheduler': kwargs.get('scheduler'),
        'scheduler_step': kwargs.get('scheduler_step'),
        'amp': kwargs.get('amp'),
        'grad_clip': kwargs.get('grad_clip'),
        'compile': kwargs.get('compile', False),
        'metrics': kwargs.get('metrics') or {},
        'snapshot': kwargs.get('snapshot'),
        'tb_log_dir': kwargs.get('tb_log_dir'),
    }
    verbose = config['verbose']

    if config['device'] is None:
        from .reproducibility import get_device
        config['device'] = get_device(verbose=False)
    device = torch.device(config['device'])

    if config['save_path'] is not None:
        config['save_path'] = Path(config['save_path'])
        config['save_path'].parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    if 'train_loader' in kwargs:
        train_loader = kwargs['train_loader']
    elif all(k in kwargs for k in ('train_inputs', 'train_targets')):
        train_loader = _make_loader(kwargs['train_inputs'], kwargs['train_targets'],
                                    config['batch_size'], shuffle=True)
    else:
        raise ValueError("Must provide either train_loader or (train_inputs, train_targets)")

    if 'val_loader' in kwargs and kwargs['val_loader'] is not None:
        val_loader = kwargs['val_loader']
    elif all(k in kwargs for k in ('val_inputs', 'val_targets')):
        val_loader = _make_loader(kwargs['val_inputs'], kwargs['val_targets'],
                                  config['batch_size'], shuffle=False)
    else:
        val_loader = None
    has_validation = val_loader is not None

    if not has_validation and config['early_stopping']:
        if verbose:
            print("Early stopping disabled - no validation set provided")
        config['early_stopping'] = False

    # ----------------------------------------------------- model and tricks
    model.to(device)
    forward_model = torch.compile(model) if config['compile'] else model

    amp_dtype = _resolve_amp(config['amp'], device.type, verbose)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    def autocast():
        if amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp_dtype)

    scheduler = config['scheduler']
    is_plateau = isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    step_per_batch = (config['scheduler_step'] == 'batch'
                      or (config['scheduler_step'] is None and isinstance(scheduler, _BATCH_SCHEDULERS)))
    if verbose and config['early_stopping'] and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
        print("ℹ️  Note: early_stopping with OneCycleLR can stop during the LR warm-up phase; "
              "consider early_stopping=False with return_best_model=True.")

    metrics: Dict[str, Any] = {}
    for name, metric in config['metrics'].items():
        metrics[name] = metric.to(device) if hasattr(metric, 'to') and hasattr(metric, 'compute') else metric

    writer = None
    if config['tb_log_dir'] is not None:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(config['tb_log_dir']))

    history: Dict[str, Any] = {'train_loss': [], 'val_loss': [], 'lr': [], 'epoch_time': [], 'best_epoch': None}
    for name in metrics:
        history[f'val_{name}'] = []
    snapshot = config['snapshot']
    if snapshot is not None:
        snapshot, history['snapshots'] = snapshot.to(device), []

    best_val_loss = float('inf')
    best_state = None
    epochs_no_improve = 0

    epochs = range(config['num_epochs'])
    epoch_pbar = tqdm(epochs, desc=f'{model.__class__.__name__} Training', position=0, leave=True) if verbose else epochs

    for epoch in epoch_pbar:
        start = time.perf_counter()

        # ------------------------------------------------------- training
        model.train()
        running_loss, n_samples = 0.0, 0
        train_iter = tqdm(train_loader, desc='Training', position=1, leave=False) if verbose else train_loader

        for batch in train_iter:
            inputs, targets = _split_batch(batch)
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)
            with autocast():
                outputs = forward_model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            if config['grad_clip'] is not None:
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            scaler.step(optimiser)
            scaler.update()

            if scheduler is not None and step_per_batch:
                scheduler.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            n_samples += batch_size
            if verbose:
                train_iter.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss = running_loss / max(n_samples, 1)
        history['train_loss'].append(train_loss)
        history['lr'].append(optimiser.param_groups[0]['lr'])
        if verbose:
            train_iter.close()

        # ----------------------------------------------------- validation
        val_loss = None
        if has_validation:
            model.eval()
            running_loss, n_samples = 0.0, 0
            callable_sums = {name: 0.0 for name, m in metrics.items() if not hasattr(m, 'compute')}
            val_iter = tqdm(val_loader, desc='Validation', position=1, leave=False) if verbose else val_loader

            with torch.inference_mode():
                for batch in val_iter:
                    inputs, targets = _split_batch(batch)
                    inputs = inputs.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)

                    with autocast():
                        outputs = forward_model(inputs)
                        loss = criterion(outputs, targets)

                    batch_size = inputs.size(0)
                    running_loss += loss.item() * batch_size
                    n_samples += batch_size

                    for name, metric in metrics.items():
                        if hasattr(metric, 'compute'):
                            metric.update(outputs.float(), targets)
                        else:
                            callable_sums[name] += float(metric(outputs.float(), targets)) * batch_size

            if verbose:
                val_iter.close()

            val_loss = running_loss / max(n_samples, 1)
            history['val_loss'].append(val_loss)

            for name, metric in metrics.items():
                if hasattr(metric, 'compute'):
                    value = float(metric.compute())
                    metric.reset()
                else:
                    value = callable_sums[name] / max(n_samples, 1)
                history[f'val_{name}'].append(value)

            # Track the best weights whether or not early stopping is on
            if val_loss < best_val_loss - config['tolerance']:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                history['best_epoch'] = epoch + 1
                epochs_no_improve = 0
                if config['save_path'] is not None:
                    torch.save(model.state_dict(), config['save_path'])
            else:
                epochs_no_improve += 1

        if snapshot is not None:
            model.eval()
            with torch.inference_mode(), autocast():
                history['snapshots'].append(forward_model(snapshot).float().cpu())

        # ------------------------------------------------------ scheduler
        if scheduler is not None and not step_per_batch:
            if is_plateau:
                scheduler.step(val_loss if val_loss is not None else train_loss)
            else:
                scheduler.step()

        history['epoch_time'].append(time.perf_counter() - start)

        # -------------------------------------------------------- logging
        if writer is not None:
            writer.add_scalar('loss/train', train_loss, epoch)
            writer.add_scalar('lr', history['lr'][-1], epoch)
            if val_loss is not None:
                writer.add_scalar('loss/val', val_loss, epoch)
                for name in metrics:
                    writer.add_scalar(f'metrics/{name}', history[f'val_{name}'][-1], epoch)

        if verbose:
            postfix = {'train_loss': f'{train_loss:.4f}'}
            if val_loss is not None:
                postfix['val_loss'] = f'{val_loss:.4f}'
                postfix['best'] = f'{best_val_loss:.4f}'
                for name in metrics:
                    postfix[name] = f"{history[f'val_{name}'][-1]:.4f}"
            epoch_pbar.set_postfix(postfix)

        if config['early_stopping'] and epochs_no_improve >= config['patience']:
            if verbose:
                epoch_pbar.write(f'Early stopping at epoch {epoch + 1} '
                                 f'(best epoch: {history["best_epoch"]}, val_loss: {best_val_loss:.4f})')
            break

    if verbose:
        epoch_pbar.close()
    if writer is not None:
        writer.close()

    if config['return_best_model'] and best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f'Restored best model from epoch {history["best_epoch"]} (val_loss: {best_val_loss:.4f})')
    elif config['save_path'] is not None and best_state is not None and verbose:
        print(f'Best model (epoch {history["best_epoch"]}) saved at {config["save_path"]}')

    if config['plot_loss']:
        plot_loss(history['train_loss'], history['val_loss'] or None)

    if config['return_history']:
        return model, history
    return model
