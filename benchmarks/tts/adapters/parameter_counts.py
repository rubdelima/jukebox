"""Count the loaded pipeline, including dynamic-quantized packed tensors.

No torch import or model initialization. Standard nn.Parameter enumeration omits
Torch quantized Linear/Embedding weights: their public weight()/bias() accessors
are included too. Exact registered tensor aliases and reused modules are counted
once. Each packed accessor is inspected once, without retaining unpacked copies.
Counts describe tensor elements, not RAM bytes, activation buffers or MACs.
"""


def _tensor_key(tensor):
    pointer = getattr(tensor, "data_ptr", None)
    if callable(pointer):
        return (str(getattr(tensor, "device", "")), pointer(), tensor.numel(),
                str(getattr(tensor, "dtype", "")))
    return ("object", id(tensor))


def _floating(tensor):
    method = getattr(tensor, "is_floating_point", None)
    return bool(method()) if callable(method) else True


def count_pipeline_parameters(components):
    """Return global counts and globally deduplicated per-component ownership.

    `components` maps names to loaded modules exposing parameters()/modules().
    Overlapping component trees assign shared tensors to the first component.
    Packed representations in distinct quantized modules are distinct stored
    weights, even when derived from the same source weights before conversion.
    """
    fields = ("total_parameters", "floating_parameters", "registered_parameters",
              "packed_weight_parameters", "packed_bias_parameters")
    counts = {name: dict.fromkeys(fields, 0) for name in components}
    seen_ids, seen_storage, seen_modules = set(), set(), set()
    for name, component in components.items():
        if component is None:
            continue
        for parameter in component.parameters():
            key = _tensor_key(parameter)
            if id(parameter) in seen_ids or key in seen_storage:
                continue
            seen_ids.add(id(parameter))
            seen_storage.add(key)
            n = int(parameter.numel())
            counts[name]["registered_parameters"] += n
            counts[name]["total_parameters"] += n
            if _floating(parameter):
                counts[name]["floating_parameters"] += n
    for name, component in components.items():
        if component is None:
            continue
        for module in component.modules():
            if id(module) in seen_modules:
                continue
            seen_modules.add(id(module))
            # nn.Linear/Embedding have noncallable Parameter weight attributes;
            # dynamic quantized versions expose callable packed-weight accessors.
            accessor = getattr(module, "weight", None)
            if not callable(accessor):
                continue
            for role in ("weight", "bias"):
                getter = getattr(module, role, None)
                if not callable(getter):
                    continue
                tensor = getter()
                if tensor is None:
                    continue
                if id(tensor) in seen_ids or _tensor_key(tensor) in seen_storage:
                    continue
                n = int(tensor.numel())
                counts[name][f"packed_{role}_parameters"] += n
                counts[name]["total_parameters"] += n
                if _floating(tensor):
                    counts[name]["floating_parameters"] += n
    total = {field: sum(c[field] for c in counts.values()) for field in fields}
    return {**total, "components": counts,
            "method": "unique registered tensor elements plus unregistered callable packed weight()/bias(); shared modules counted once"}
