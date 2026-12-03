"""Tests for the exercise checker (transforms v1/v2) and the code-along helpers."""

import json

import pytest
import torch

import utils
from utils.core import ExerciseChecker
from utils.helpers import _extract_exercise

transforms = pytest.importorskip('torchvision.transforms')
from torchvision.transforms import v2  # noqa: E402

EXPECTED = {
    'contains': ['Resize', 'RandomHorizontalFlip', 'ToTensor', 'Normalize'],
    'resize_size': [128, 128],
    'flip_probability': 0.5,
    'rotation_degrees': 15,
    'norm_mean': [0.5],
    'norm_std': [0.25],
}
EXERCISE = {'hints': ['Use Resize, flips, rotation and Normalize']}


@pytest.fixture
def checker():
    return ExerciseChecker('SE04')


def test_transforms_v1_pass(checker):
    t = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.25]),
    ])
    assert checker._check_transforms(t, EXPECTED, 'train_transform', EXERCISE)


def test_transforms_v2_pass(checker):
    t = v2.Compose([
        v2.Resize((128, 128)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(15),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5], [0.25]),
    ])
    assert checker._check_transforms(t, EXPECTED, 'train_transform', EXERCISE)


def test_transforms_wrong_parameters_fail(checker, capsys):
    t = v2.Compose([
        v2.Resize((64, 64)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(15),
        v2.ToImage(),
        v2.Normalize([0.5], [0.25]),
    ])
    assert not checker._check_transforms(t, EXPECTED, 'train_transform', EXERCISE)
    assert 'resize' in capsys.readouterr().out.lower()


def test_extract_exercise_from_notebook():
    nb = {'cells': [
        {'cell_type': 'markdown', 'source': ['# Exercise 1']},
        {'cell_type': 'code', 'source': ['# Exercise 1: build a tensor\n', 'x = 1\n']},
        {'cell_type': 'code', 'source': ['# Exercise 10: later\n', 'y = 2\n']},
    ]}
    assert _extract_exercise(nb, 1).endswith('x = 1\n')
    assert 'y = 2' in _extract_exercise(nb, 10)
    assert _extract_exercise(nb, 2) is None


def test_show_solution_reads_local_solutions(capsys):
    code = utils.show_solution('SE04', 4)
    assert code is not None and 'Exercise 4' in code
    assert 'Solution for SE04' in capsys.readouterr().out


def test_catch_up_loads_registered_checkpoint(tmp_path, monkeypatch):
    weights = torch.nn.Linear(2, 1).state_dict()
    src = tmp_path / 'src.pt'
    torch.save(weights, src)
    registry = {'SE00_demo': {'url': src.as_uri(), 'filename': 'demo.pt', 'description': 'demo'}}
    monkeypatch.setattr('utils.helpers._load_registry', lambda: registry)

    model = utils.catch_up('SE00_demo', model=torch.nn.Linear(2, 1), cache_dir=tmp_path / 'cache')
    assert torch.equal(model.weight, weights['weight'])
    assert (tmp_path / 'cache' / 'demo.pt').exists()

    with pytest.raises(KeyError):
        utils.catch_up('missing')


def test_checkpoint_registry_is_valid_json():
    with open(utils.find_project_root() / 'utils' / 'checkpoints.json') as f:
        json.load(f)
