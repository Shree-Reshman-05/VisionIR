"""
Utility functions specific to the Enhancement module.
"""

from torch import nn


def default_init_weights(
    module_list: list, scale: float = 1.0, bias_fill: float = 0.0
) -> None:
    """
    Initialize network weights using Kaiming Normal initialization.

    Args:
        module_list (list): List of modules to initialize.
        scale (float): Scaling factor for the weights.
        bias_fill (float): Value to fill the bias.
    """
    if not isinstance(module_list, list):
        module_list = [module_list]

    for module in module_list:
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, a=0, mode="fan_in", nonlinearity="leaky_relu"
                )
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, a=0, mode="fan_in", nonlinearity="leaky_relu"
                )
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, bias_fill)


def make_layer(block: nn.Module, num_blocks: int) -> nn.Sequential:
    """
    Creates a sequential container of repeating blocks.

    Args:
        block (nn.Module): The block class to repeat.
        num_blocks (int): Number of times to repeat the block.

    Returns:
        nn.Sequential: Sequential container of blocks.
    """
    layers = []
    for _ in range(num_blocks):
        layers.append(block())
    return nn.Sequential(*layers)
