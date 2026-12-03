import torch
import torch.nn as nn


def get_activation(name):
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1)
    return nn.ReLU()


# strictly dense layers here. no conv2d, no pooling, don't even think about it.
class DigitMLP(nn.Module):
    def __init__(
        self,
        input_dim=784,
        hidden_sizes=(512, 256, 128),
        num_classes=10,
        activation="relu",
        dropout=0.2,
        use_batchnorm=True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.num_classes = num_classes
        self.activation_name = activation
        self.dropout_rate = float(dropout)
        self.use_batchnorm = bool(use_batchnorm)

        self.flatten = nn.Flatten()
        # keep ModuleList named 'blocks' so saved checkpoints don't break on load
        self.blocks = nn.ModuleList()

        in_features = input_dim
        for h in self.hidden_sizes:
            layers = [nn.Linear(in_features, h)]
            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(get_activation(activation))
            if self.dropout_rate > 0.0:
                layers.append(nn.Dropout(self.dropout_rate))
            self.blocks.append(nn.Sequential(*layers))
            in_features = h

        self.output_layer = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)

    # same forward pass, just hoarding hidden states for the PCA plot in evaluate.py
    def forward_with_activations(self, x):
        x = self.flatten(x)
        acts = []
        for block in self.blocks:
            x = block(x)
            acts.append(x)
        return self.output_layer(x), acts


def model_summary(model):
    dims = [model.input_dim, *model.hidden_sizes, model.num_classes]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # batchnorm has scale/shift params too, so count Linear weights separately for the report table
    weights = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    biases = sum(
        m.bias.numel() for m in model.modules() if isinstance(m, nn.Linear) and m.bias is not None
    )
    return {
        "layer_dims": dims,
        "num_hidden_layers": len(model.hidden_sizes),
        "num_total_layers": len(dims) - 1,
        "total_neurons": sum(model.hidden_sizes) + model.num_classes,
        "hidden_neurons": sum(model.hidden_sizes),
        "linear_weights": weights,
        "linear_biases": biases,
        "trainable_params": trainable,
        "activation": model.activation_name,
        "dropout": model.dropout_rate,
        "batchnorm": model.use_batchnorm,
    }


if __name__ == "__main__":
    net = DigitMLP(hidden_sizes=(512, 256, 128), activation="gelu", dropout=0.0, use_batchnorm=True)
    x = torch.randn(4, 1, 28, 28)
    print("Output shape:", tuple(net(x).shape))
    print(model_summary(net))
