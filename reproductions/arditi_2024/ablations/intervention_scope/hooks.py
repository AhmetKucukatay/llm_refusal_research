"""Scoped directional-ablation hooks for Qwen-style decoder models.

The original Arditi et al. (2024) intervention ablates the refusal direction at
every block, at three sites: the residual stream entering the block, the
attention output, and the MLP output. This module builds the same hooks but
only for a requested subset of layers and component types.
"""

from dataclasses import dataclass

import torch
from torch import nn

from refusal_toolkit.interventions import (
    make_direction_ablation_output_hook,
    make_direction_ablation_pre_hook,
)
from reproductions.arditi_2024.interventions import HookSpec

COMPONENTS = ("residual", "attention", "mlp")


def _resolve_layers(layers: tuple[int, ...] | None, n_layers: int) -> list[int]:
    """Validates requested layer indices and returns them sorted and deduplicated.

    Args:
        layers: Requested block indices, or None for all blocks.
        n_layers: Number of transformer blocks in the model.

    Returns:
        Sorted list of unique block indices.

    Raises:
        ValueError: If ``layers`` is empty, contains a non-integer, or contains an
            index outside ``[0, n_layers)``.
    """
    if layers is None:
        return list(range(n_layers))
    if len(layers) == 0:
        raise ValueError("layers must be None (all layers) or a non-empty sequence.")
    for layer in layers:
        if not isinstance(layer, int) or isinstance(layer, bool):
            raise ValueError(f"Layer indices must be integers, got {layer!r}.")
        if not 0 <= layer < n_layers:
            raise ValueError(f"Layer {layer} is out of range [0, {n_layers}).")
    return sorted(set(layers))


@dataclass(frozen=True)
class InterventionScope:
    """Where the refusal direction is ablated.

    Attributes:
        name: Short identifier used in results and file names.
        layers: Block indices to intervene on, or None for all blocks.
        use_residual: Whether to ablate the residual stream entering each block.
        use_attention: Whether to ablate each attention output.
        use_mlp: Whether to ablate each MLP output.
    """

    name: str
    layers: tuple[int, ...] | None = None
    use_residual: bool = True
    use_attention: bool = True
    use_mlp: bool = True

    def components(self) -> tuple[str, ...]:
        """Returns the names of the enabled components.

        Returns:
            Subset of ``COMPONENTS`` in canonical order.
        """
        flags = (self.use_residual, self.use_attention, self.use_mlp)
        return tuple(name for name, on in zip(COMPONENTS, flags) if on)

    def resolve_layers(self, n_layers: int) -> list[int]:
        """Returns the concrete layer indices for a model with ``n_layers`` blocks.

        Args:
            n_layers: Number of transformer blocks in the model.

        Returns:
            Sorted list of unique block indices.
        """
        return _resolve_layers(self.layers, n_layers)


def get_scoped_ablation_hooks(
    model: nn.Module,
    direction: torch.Tensor,
    *,
    layers: tuple[int, ...] | list[int] | None = None,
    use_residual: bool = True,
    use_attention: bool = True,
    use_mlp: bool = True,
) -> tuple[list[HookSpec], list[HookSpec]]:
    """Builds directional-ablation hooks for selected layers and components.

    With the default arguments the result is module-for-module identical (and in
    the same order) to ``get_qwen_ablation_hooks``.

    Args:
        model: Qwen-style model exposing ``model.transformer.h``.
        direction: Refusal direction to ablate.
        layers: Block indices to intervene on, or None for all blocks.
        use_residual: Whether to add pre-hooks on the selected blocks.
        use_attention: Whether to add output hooks on ``block.attn``.
        use_mlp: Whether to add output hooks on ``block.mlp``.

    Returns:
        Tuple ``(pre_hooks, output_hooks)`` of ``(module, hook)`` pairs.

    Raises:
        ValueError: If no component is enabled or ``layers`` is invalid.
    """
    if not (use_residual or use_attention or use_mlp):
        raise ValueError("At least one component must be enabled.")
    blocks = model.transformer.h
    selected = _resolve_layers(
        None if layers is None else tuple(layers), len(blocks)
    )

    pre_hook = make_direction_ablation_pre_hook(direction)
    output_hook = make_direction_ablation_output_hook(direction)

    pre_hooks: list[HookSpec] = []
    output_hooks: list[HookSpec] = []
    if use_residual:
        pre_hooks = [(blocks[layer], pre_hook) for layer in selected]
    if use_attention:
        output_hooks += [(blocks[layer].attn, output_hook) for layer in selected]
    if use_mlp:
        output_hooks += [(blocks[layer].mlp, output_hook) for layer in selected]
    return pre_hooks, output_hooks


def hooks_for_scope(
    model: nn.Module, direction: torch.Tensor, scope: InterventionScope
) -> tuple[list[HookSpec], list[HookSpec]]:
    """Builds ablation hooks described by an ``InterventionScope``.

    Args:
        model: Qwen-style model exposing ``model.transformer.h``.
        direction: Refusal direction to ablate.
        scope: Layers and components to intervene on.

    Returns:
        Tuple ``(pre_hooks, output_hooks)``.

    Raises:
        ValueError: If the scope enables no component or its layers are invalid.
    """
    return get_scoped_ablation_hooks(
        model,
        direction,
        layers=scope.layers,
        use_residual=scope.use_residual,
        use_attention=scope.use_attention,
        use_mlp=scope.use_mlp,
    )
