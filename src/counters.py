"""Parameter and multiply-accumulate counters."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def count_macs(
    model: nn.Module, input_shape: Tuple[int, int, int] = (3, 32, 32), device: Optional[torch.device] = None
) -> int:
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    mac_counter = {"total": 0}
    hooks = []

    def conv_hook(module, inputs, output):
        batch_size = output.shape[0]
        kernel_h, kernel_w = module.kernel_size
        per_output = (module.in_channels // module.groups) * kernel_h * kernel_w
        mac_counter["total"] += int(output.numel() * per_output / batch_size)

    def linear_hook(module, inputs, output):
        batch_size = output.shape[0]
        mac_counter["total"] += int(output.numel() * module.in_features / batch_size)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, *input_shape, device=device))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return mac_counter["total"]
