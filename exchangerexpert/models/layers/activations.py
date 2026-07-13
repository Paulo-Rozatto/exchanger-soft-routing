from torch import nn

_ACT_LAYER_DEFAULT = dict(
    silu=nn.SiLU,
    swish=nn.SiLU,
    mish=nn.Mish,
    relu=nn.ReLU,
    relu6=nn.ReLU6,
    leaky_relu=nn.LeakyReLU,
    elu=nn.ELU,
    prelu=nn.PReLU,
    celu=nn.CELU,
    selu=nn.SELU,
    gelu=nn.GELU,
    sigmoid=nn.Sigmoid,
    tanh=nn.Tanh,
    hardsigmoid=nn.Hardsigmoid,
    hardswish=nn.Hardswish,
    identity=nn.Identity,
)


def get_act_layer(name: str):
    try:
        return _ACT_LAYER_DEFAULT[name.lower()]
    except KeyError:
        raise ValueError(f"Unsupported activation function: {name}")
