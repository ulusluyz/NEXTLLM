"""Deduplicated AdamW groups: matrix weights decay; norm and bias parameters do not."""
import math

def adamw_groups(model, weight_decay):
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    decay, no_decay = [], []
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        (no_decay if parameter.ndim < 2 else decay).append(parameter)
    return [{'params':decay,'weight_decay':weight_decay,'group_name':'matrix_weights'},
            {'params':no_decay,'weight_decay':0.,'group_name':'norm_and_bias'}]
