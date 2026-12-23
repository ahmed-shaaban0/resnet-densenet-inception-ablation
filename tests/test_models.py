import pytest
import torch

from src.counters import count_macs, count_params
from src.models import (
    build_densenet_mini,
    build_inception_mini,
    build_noconcat_mini,
    build_noreduce_mini,
    build_plain_mini,
    build_resnet_mini,
)

# (builder, parameters, MACs per 32x32 image) as reported in the notebook
CASES = [
    (build_resnet_mini, 696_618, 105_743_616),
    (build_plain_mini, 685_994, 104_695_040),
    (build_densenet_mini, 690_346, 288_131_664),
    (build_noconcat_mini, 746_474, 332_497_216),
    (build_inception_mini, 687_266, 111_646_016),
    (build_noreduce_mini, 1_474_186, 198_022_464),
]


@pytest.mark.parametrize("build, params, macs", CASES, ids=[c[0].__name__ for c in CASES])
def test_parameters_and_macs_match_the_report(build, params, macs):
    m = build()
    assert count_params(m) == params
    assert count_macs(m) == macs


@pytest.mark.parametrize("build", [c[0] for c in CASES], ids=[c[0].__name__ for c in CASES])
def test_forward_and_backward(build):
    m = build()
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    out.sum().backward()
    assert m.first_conv.weight.grad.abs().sum() > 0


def test_full_models_share_one_parameter_budget():
    n = [count_params(b()) for b in (build_resnet_mini, build_densenet_mini, build_inception_mini)]
    assert max(n) / min(n) < 1.02
