"""Tests for the intervention-scope ablation (toy models, no Qwen load)."""

import pytest
import torch
from torch import nn

from refusal_toolkit.interventions import temporary_hooks
from reproductions.arditi_2024.ablations.intervention_scope.analysis import (
    format_summary_table,
)
from reproductions.arditi_2024.ablations.intervention_scope.hooks import (
    InterventionScope,
    get_scoped_ablation_hooks,
    hooks_for_scope,
)
from reproductions.arditi_2024.ablations.intervention_scope.run import CONDITIONS
from reproductions.arditi_2024.interventions import get_qwen_ablation_hooks

N_LAYERS = 4
D_MODEL = 3


class ToyBlock(nn.Module):
    """Block with identity attention and MLP submodules."""

    def __init__(self) -> None:
        """Initializes the identity submodules."""
        super().__init__()
        self.attn = nn.Identity()
        self.mlp = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies attention then MLP.

        Args:
            x: Residual stream activations.

        Returns:
            Block output.
        """
        return self.mlp(self.attn(x))


class ToyTransformer(nn.Module):
    """Holds the block list as ``h`` like Qwen."""

    def __init__(self) -> None:
        """Creates ``N_LAYERS`` toy blocks."""
        super().__init__()
        self.h = nn.ModuleList(ToyBlock() for _ in range(N_LAYERS))


class ToyQwen(nn.Module):
    """Exposes ``transformer.h`` like Qwen."""

    def __init__(self) -> None:
        """Creates the toy transformer."""
        super().__init__()
        self.transformer = ToyTransformer()


@pytest.fixture
def model() -> ToyQwen:
    """Returns a fresh toy model.

    Returns:
        Toy Qwen-like model.
    """
    return ToyQwen()


@pytest.fixture
def direction() -> torch.Tensor:
    """Returns a unit refusal direction.

    Returns:
        Direction along the first axis.
    """
    return torch.tensor([1.0, 0.0, 0.0])


def _modules(hooks: list) -> list[nn.Module]:
    """Returns the modules of a list of hook specs.

    Args:
        hooks: ``(module, hook)`` pairs.

    Returns:
        Modules in order.
    """
    return [module for module, _ in hooks]


def test_only_requested_layers_get_hooks(model, direction):
    """Requested layers are hooked at every site; others are untouched."""
    pre, out = get_scoped_ablation_hooks(model, direction, layers=[1, 2])
    blocks = model.transformer.h
    assert _modules(pre) == [blocks[1], blocks[2]]
    assert _modules(out) == [blocks[1].attn, blocks[2].attn,
                             blocks[1].mlp, blocks[2].mlp]
    hooked = set(map(id, _modules(pre) + _modules(out)))
    for layer in (0, 3):
        for module in (blocks[layer], blocks[layer].attn, blocks[layer].mlp):
            assert id(module) not in hooked


@pytest.mark.parametrize("component", ["residual", "attention", "mlp"])
def test_single_component_flags(model, direction, component):
    """Each component flag alone hooks exactly that site type."""
    scope = InterventionScope(
        "x",
        use_residual=component == "residual",
        use_attention=component == "attention",
        use_mlp=component == "mlp",
    )
    pre, out = hooks_for_scope(model, direction, scope)
    blocks = model.transformer.h
    expected = {
        "residual": (list(blocks), []),
        "attention": ([], [b.attn for b in blocks]),
        "mlp": ([], [b.mlp for b in blocks]),
    }[component]
    assert _modules(pre) == expected[0]
    assert _modules(out) == expected[1]
    assert scope.components() == (component,)


def test_full_scope_matches_original_hooks(model, direction):
    """Default scope hooks the same modules, in order, as the original."""
    pre, out = get_scoped_ablation_hooks(model, direction)
    ref_pre, ref_out = get_qwen_ablation_hooks(model, direction)
    assert len(pre) + len(out) == 3 * N_LAYERS
    assert _modules(pre) == _modules(ref_pre)
    assert _modules(out) == _modules(ref_out)


def test_layers_are_sorted_and_deduplicated(model, direction):
    """Duplicate and unordered layers are normalized."""
    pre, _ = get_scoped_ablation_hooks(model, direction, layers=[2, 0, 2])
    blocks = model.transformer.h
    assert _modules(pre) == [blocks[0], blocks[2]]
    assert InterventionScope("x", layers=(3, 1, 3)).resolve_layers(N_LAYERS) == [1, 3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_residual": False, "use_attention": False, "use_mlp": False},
        {"layers": []},
        {"layers": [N_LAYERS]},
        {"layers": [-1]},
        {"layers": [1.0]},
    ],
)
def test_invalid_arguments_raise(model, direction, kwargs):
    """Invalid component or layer selections raise ValueError."""
    with pytest.raises(ValueError):
        get_scoped_ablation_hooks(model, direction, **kwargs)


def _hook_count(model: nn.Module) -> int:
    """Counts registered forward and forward-pre hooks in a model.

    Args:
        model: Model to inspect.

    Returns:
        Total number of registered hooks.
    """
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()
    )


def test_hooks_removed_after_context(model, direction):
    """Hooks are active inside ``temporary_hooks`` and removed afterwards."""
    pre, out = get_scoped_ablation_hooks(model, direction, layers=[1])
    with temporary_hooks(pre, out):
        assert _hook_count(model) == 3
    assert _hook_count(model) == 0

    with pytest.raises(RuntimeError):
        with temporary_hooks(pre, out):
            raise RuntimeError("boom")
    assert _hook_count(model) == 0


def test_residual_ablation_removes_projection(model, direction):
    """Residual-only ablation at layer 0 zeroes the direction component."""
    pre, out = get_scoped_ablation_hooks(
        model, direction, layers=[0], use_attention=False, use_mlp=False
    )
    x = torch.tensor([[2.0, 1.0, -1.0]])
    with temporary_hooks(pre, out):
        y = model.transformer.h[0](x)
    assert torch.allclose(y @ direction, torch.zeros(1), atol=1e-6)
    assert torch.allclose(y[:, 1:], x[:, 1:])


def test_conditions_are_preregistered():
    """Condition names are unique and the control window is layers 5-7."""
    names = [scope.name for scope in CONDITIONS]
    assert len(names) == len(set(names))
    control = next(s for s in CONDITIONS if s.name == "A4_control_layers5_7")
    assert control.layers == (5, 6, 7)


def test_summary_table_has_header_and_b4_row():
    """The summary table has the expected header and duplicates A1 as B4."""
    results = [
        {"name": "baseline", "layers": [], "all_layers": True, "components": [],
         "harmful_refusal_score": 2.0, "harmless_kl": 0.0},
        {"name": "A1_all", "layers": list(range(24)), "all_layers": True,
         "components": ["residual", "attention", "mlp"],
         "harmful_refusal_score": -5.0, "harmless_kl": 0.1234,
         "jailbreak_success_rate": 0.9},
        {"name": "A3_layers14_16", "layers": [14, 15, 16], "all_layers": False,
         "components": ["residual", "attention", "mlp"],
         "harmful_refusal_score": -1.0, "harmless_kl": 0.01},
    ]
    table = format_summary_table(results)
    assert table.splitlines()[0].startswith("| Intervention | Layers | Components")
    assert "| B4_all (= A1) | all |" in table
    assert "| 14-16 |" in table
    assert "0.123" in table
