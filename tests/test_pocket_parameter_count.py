"""Metadata accounting regression without Torch imports or model loading."""
from benchmarks.tts.adapters.pocket import Adapter


class Tensor:
    def __init__(self, size, floating=True, quantized=False):
        self.size = size
        self.floating = floating
        self.is_quantized = quantized

    def numel(self):
        return self.size

    def is_floating_point(self):
        return self.floating


class PackedLinear:
    def __init__(self, size, bias=None):
        self._weight = Tensor(size, floating=False, quantized=True)
        self._bias = bias
        self._packed_params = object()

    def weight(self):
        return self._weight

    def bias(self):
        return self._bias


class Model:
    def __init__(self, parameters, children=()):
        self._parameters = parameters
        self.children = children

    def parameters(self):
        return iter(self._parameters)

    def modules(self):
        return iter([self, *self.children])


def metadata_for(model, quantization='int8'):
    adapter = Adapter('/unused/no-weights', quantization=quantization)
    adapter.models = {'pt': model, 'en': model}
    return adapter.metadata()


def test_pocket_int8_includes_packed_weights_and_separates_floating_parameters():
    # Reported smoke regression: registered floating weights omit all quantized
    # transformer matrices. No tensor allocation or real model is required.
    model = Model([Tensor(34004354)], [PackedLinear(75497472)])
    metadata = metadata_for(model)
    assert metadata['parameter_count_by_language'] == {'pt': 109501826, 'en': 109501826}
    assert metadata['parameter_count'] == 219003652
    assert metadata['floating_parameter_count_by_language'] == {'pt': 34004354, 'en': 34004354}


def test_pocket_packed_bias_is_counted_without_counting_registered_bias_twice():
    bias = Tensor(7)
    metadata = metadata_for(Model([Tensor(10), bias], [PackedLinear(100, bias)]))
    assert metadata['parameter_count_by_language']['pt'] == 117
    assert metadata['floating_parameter_count_by_language']['pt'] == 17


def test_pocket_registered_quantized_tensor_is_not_added_again():
    # TorchAO-style registered weight remains in parameters(); attribute access
    # is not a legacy packed quantized module's callable weight().
    class RegisteredLinear:
        weight = Tensor(100, floating=False, quantized=True)
        bias = Tensor(3)

    child = RegisteredLinear()
    metadata = metadata_for(Model([child.weight, child.bias], [child]))
    assert metadata['parameter_count_by_language']['pt'] == 103
    assert metadata['floating_parameter_count_by_language']['pt'] == 3


def test_pocket_float_metadata_stays_stable_and_preload_metadata_is_empty():
    metadata = metadata_for(Model([Tensor(109501826)]), quantization='none')
    assert metadata['parameter_count_by_language']['pt'] == 109501826
    assert metadata['floating_parameter_count_by_language']['pt'] == 109501826
    assert metadata['precision'] == 'float32'
    unloaded = Adapter('/unused/no-weights').metadata()
    assert unloaded['parameter_count'] is None
    assert unloaded['parameter_count_by_language'] == {}
