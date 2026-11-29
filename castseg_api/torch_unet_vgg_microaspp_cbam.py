# -*- coding: utf-8 -*-
"""
Reimplementation of the TensorFlow/Keras unet_vgg_microaspp_cbam architecture in PyTorch.

Notes:
- The implementation parses the Keras model_config and inbound_nodes directly and
  executes the graph layer by layer following the original topology.
- Intermediate tensors keep the NHWC layout, exactly as in Keras, which simplifies
  weight conversion and numerical alignment.
- Weighted modules are registered under their original Keras layer names so that
  convert_tf_weights_to_torch.py can map weights one by one.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def read_keras_config_and_shapes(weights_path):
    # Lazy import: h5py is only needed when loading Keras .h5/.keras weights,
    # so it can be excluded from the deployment package entirely.
    import h5py

    weights_path = str(weights_path)
    with h5py.File(weights_path, "r") as handle:
        config = json.loads(handle.attrs["model_config"])
        weights_group = handle["model_weights"]
        shapes = {}

        for name in weights_group.keys():
            if name == "layer_names" or name not in weights_group:
                continue
            inner = weights_group[name]
            if name not in inner:
                continue
            layer_group = inner[name]
            datasets = {}
            for key in layer_group.keys():
                datasets[key] = tuple(layer_group[key].shape)
            if datasets:
                shapes[name] = datasets

    return config, shapes


class KerasConv2D(nn.Module):
    def __init__(self, layer_config, weight_shapes):
        super().__init__()

        kernel_shape = weight_shapes["kernel:0"]
        out_channels, in_channels, kernel_h, kernel_w = (
            kernel_shape[3], kernel_shape[2], kernel_shape[0], kernel_shape[1]
        )

        strides = tuple(layer_config.get("strides", [1, 1]))
        dilation = tuple(layer_config.get("dilation_rate", [1, 1]))
        padding = layer_config.get("padding", "valid")
        use_bias = bool(layer_config.get("use_bias", True))
        self.activation_name = layer_config.get("activation", "linear")

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_h, kernel_w),
            stride=strides,
            dilation=dilation,
            padding=0,
            bias=use_bias,
        )

        if padding == "same":
            pad_h = (kernel_h - 1) * dilation[0]
            pad_w = (kernel_w - 1) * dilation[1]
            self.pad = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
        else:
            self.pad = (0, 0, 0, 0)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        if any(self.pad):
            x = F.pad(x, self.pad)
        x = self.conv(x)
        x = apply_activation(x, self.activation_name, channel_dim=1)
        return x.permute(0, 2, 3, 1)


class KerasBatchNorm(nn.Module):
    def __init__(self, layer_config, weight_shapes):
        super().__init__()

        num_features = weight_shapes.get("gamma:0", weight_shapes.get("beta:0"))[0]
        epsilon = float(layer_config.get("epsilon", 1e-3))
        keras_momentum = float(layer_config.get("momentum", 0.99))
        torch_momentum = 1.0 - keras_momentum
        scale = bool(layer_config.get("scale", True))
        center = bool(layer_config.get("center", True))
        affine = scale or center

        self.bn = nn.BatchNorm2d(
            num_features,
            eps=epsilon,
            momentum=torch_momentum,
            affine=affine,
            track_running_stats=True,
        )

        if affine and not scale and self.bn.weight is not None:
            self.bn.weight.data.fill_(1.0)
            self.bn.weight.requires_grad_(False)
        if affine and not center and self.bn.bias is not None:
            self.bn.bias.data.zero_()
            self.bn.bias.requires_grad_(False)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x = self.bn(x)
        return x.permute(0, 2, 3, 1)


class KerasDense(nn.Module):
    def __init__(self, layer_config, weight_shapes):
        super().__init__()

        kernel_shape = weight_shapes["kernel:0"]
        in_features, out_features = kernel_shape[0], kernel_shape[1]
        use_bias = bool(layer_config.get("use_bias", True))
        self.activation_name = layer_config.get("activation", "linear")

        self.linear = nn.Linear(in_features, out_features, bias=use_bias)

    def forward(self, x):
        x = self.linear(x)
        return apply_activation(x, self.activation_name, channel_dim=-1)


def apply_activation(x, name, channel_dim):
    if name in ("linear", None):
        return x
    if name == "relu":
        return F.relu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "softmax":
        return F.softmax(x, dim=channel_dim)
    raise ValueError(f"unsupported activation: {name}")


class KerasFunctionalUNet(nn.Module):
    def __init__(self, config, weight_shapes):
        super().__init__()

        self.config = config
        self.layers = config["config"]["layers"]
        self.layer_by_name = {layer["name"]: layer for layer in self.layers}
        self.input_names = [
            layer["name"] for layer in self.layers if layer["class_name"] == "InputLayer"
        ]

        for layer in self.layers:
            name = layer["name"]
            cls = layer["class_name"]
            layer_config = layer.get("config", {})
            shapes = weight_shapes.get(name, {})

            if cls == "Conv2D":
                self.add_module(name, KerasConv2D(layer_config, shapes))
            elif cls == "BatchNormalization":
                self.add_module(name, KerasBatchNorm(layer_config, shapes))
            elif cls == "Dense":
                self.add_module(name, KerasDense(layer_config, shapes))

    @staticmethod
    def get_tensor(outputs, reference):
        name, node_index, tensor_index = reference[:3]
        value = outputs[name][node_index]
        if isinstance(value, (list, tuple)):
            return value[tensor_index]
        return value

    def resolve_shape_dim(self, reference, outputs):
        name, node_index, tensor_index = reference[:3]
        value = outputs[name][node_index]
        if isinstance(value, dict) and value.get("kind") == "shape_index":
            return int(value["tensor"].shape[value["index"]])
        raise ValueError(f"cannot resolve the size reference of tf.image.resize: {reference}")

    def forward(self, x):
        outputs = {}
        for name in self.input_names:
            outputs[name] = [x]

        for layer in self.layers:
            name = layer["name"]
            cls = layer["class_name"]
            if cls == "InputLayer":
                continue

            nodes = layer.get("inbound_nodes", [[]])
            node_outputs = []
            for node in nodes:
                if not node:
                    entries = []
                elif isinstance(node[0], (list, tuple)):
                    entries = node
                else:
                    entries = [node]

                args = []
                kwargs = {}

                for entry in entries:
                    input_name = entry[0]
                    node_index = entry[1]
                    tensor_index = entry[2]
                    extra = entry[3] if len(entry) > 3 else {}

                    value = self.get_tensor(outputs, [input_name, node_index, tensor_index])
                    args.append(value)
                    if extra:
                        kwargs.update(extra)

                node_outputs.append(self.apply_layer(layer, args, kwargs, outputs))

            outputs[name] = node_outputs

        final_name = self.layers[-1]["name"]
        return outputs[final_name][0]

    def apply_layer(self, layer, args, kwargs, outputs):
        name = layer["name"]
        cls = layer["class_name"]
        config = layer.get("config", {})

        if cls in ("Conv2D", "BatchNormalization", "Dense"):
            return getattr(self, name)(args[0])

        if cls == "Activation":
            return apply_activation(args[0], config.get("activation", "linear"), channel_dim=-1)

        if cls == "MaxPooling2D":
            pool_size = tuple(config["pool_size"])
            strides = tuple(config.get("strides", pool_size))
            padded = bool(config.get("padding", "valid") == "same")
            x = args[0].permute(0, 3, 1, 2)
            x = F.max_pool2d(x, kernel_size=pool_size, stride=strides, padding=1 if padded else 0)
            return x.permute(0, 2, 3, 1)

        if cls == "UpSampling2D":
            size = tuple(config.get("size", [2, 2]))
            x = args[0].permute(0, 3, 1, 2)
            x = F.interpolate(x, scale_factor=size, mode="nearest")
            return x.permute(0, 2, 3, 1)

        if cls == "GlobalAveragePooling2D":
            return args[0].mean(dim=(1, 2))

        if cls == "GlobalMaxPooling2D":
            return args[0].amax(dim=(1, 2))

        if cls == "Reshape":
            target = tuple(config["target_shape"])
            return args[0].reshape(args[0].shape[0], *target)

        if cls == "Concatenate":
            axis = config.get("axis", -1)
            return torch.cat(list(args), dim=axis)

        if cls == "Add":
            result = args[0]
            for tensor in args[1:]:
                result = result + tensor
            return result

        if cls == "Multiply":
            result = args[0]
            for tensor in args[1:]:
                result = result * tensor
            return result

        if cls == "SlicingOpLambda":
            return {
                "kind": "shape_index",
                "tensor": args[0]["tensor"],
                "index": int(kwargs.get("slice_spec", 0)),
            }

        if cls == "TFOpLambda":
            function = config.get("function", "")

            if function in ("compat.v1.shape", "shape"):
                return {"kind": "shape", "tensor": args[0]}

            if function == "expand_dims":
                return torch.unsqueeze(args[0], int(kwargs.get("axis", -1)))

            if function == "math.reduce_mean":
                axis = int(kwargs.get("axis", -1))
                keepdim = bool(kwargs.get("keepdims", False))
                return args[0].mean(dim=axis, keepdim=keepdim)

            if function == "math.reduce_max":
                axis = int(kwargs.get("axis", -1))
                keepdim = bool(kwargs.get("keepdims", False))
                return args[0].amax(dim=axis, keepdim=keepdim)

            if function == "image.resize":
                size_refs = kwargs.get("size")
                if size_refs:
                    height = self.resolve_shape_dim(size_refs[0], outputs)
                    width = self.resolve_shape_dim(size_refs[1], outputs)
                else:
                    height, width = int(args[1]), int(args[2])

                x = args[0].permute(0, 3, 1, 2)
                x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
                return x.permute(0, 2, 3, 1)

            raise ValueError(f"unsupported TFOpLambda function: {function}")

        raise ValueError(f"unsupported Keras layer type: {cls} ({name})")


def infer_shapes_from_state_dict(config, state_dict):
    shapes = {}

    for layer in config["config"]["layers"]:
        name = layer["name"]
        cls = layer["class_name"]

        if cls == "Conv2D":
            kernel_key = f"{name}.conv.weight"
            if kernel_key not in state_dict:
                continue
            out_channels, in_channels, kernel_h, kernel_w = state_dict[kernel_key].shape
            layer_shapes = {"kernel:0": (kernel_h, kernel_w, in_channels, out_channels)}
            bias_key = f"{name}.conv.bias"
            if bias_key in state_dict:
                layer_shapes["bias:0"] = tuple(state_dict[bias_key].shape)
            shapes[name] = layer_shapes

        elif cls == "BatchNormalization":
            gamma_key = f"{name}.bn.weight"
            beta_key = f"{name}.bn.bias"
            mean_key = f"{name}.bn.running_mean"
            var_key = f"{name}.bn.running_var"
            reference_key = gamma_key if gamma_key in state_dict else mean_key
            if reference_key not in state_dict:
                continue
            channels = state_dict[reference_key].shape[0]
            shapes[name] = {
                "gamma:0": (channels,),
                "beta:0": (channels,),
                "moving_mean:0": (channels,),
                "moving_variance:0": (channels,),
            }

        elif cls == "Dense":
            kernel_key = f"{name}.linear.weight"
            if kernel_key not in state_dict:
                continue
            out_features, in_features = state_dict[kernel_key].shape
            layer_shapes = {"kernel:0": (in_features, out_features)}
            bias_key = f"{name}.linear.bias"
            if bias_key in state_dict:
                layer_shapes["bias:0"] = tuple(state_dict[bias_key].shape)
            shapes[name] = layer_shapes

    return shapes


def build_torch_teacher(keras_weights_path=None, torch_weights_path=None, map_location="cpu"):
    checkpoint = None
    if torch_weights_path:
        checkpoint = torch.load(torch_weights_path, map_location=map_location)

    if keras_weights_path and Path(keras_weights_path).exists():
        config, shapes = read_keras_config_and_shapes(keras_weights_path)
    elif checkpoint is not None and "model_config" in checkpoint:
        config = checkpoint["model_config"]
        state_dict = checkpoint.get("state_dict", checkpoint)
        shapes = infer_shapes_from_state_dict(config, state_dict)
    else:
        raise FileNotFoundError(
            "Keras weights not found and the torch weights contain no model_config; "
            "the model architecture cannot be rebuilt"
        )

    model = KerasFunctionalUNet(config, shapes)

    if checkpoint is not None:
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict)

    return model
