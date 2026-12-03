"""Pack and unpack SAC observations without a replay-buffer dependency."""

from autonav.contracts.observation import CORE_SHAPES, ITEM_SHAPES
import numpy as np


def pack_observation(observation):
    return (
        observation.flatten(),
        np.concatenate([observation.field_masks[k].ravel() for k in CORE_SHAPES]),
        np.concatenate([observation.item_masks[k].ravel() for k in ITEM_SHAPES]),
    )


def unpack_observation(features, fields, items):
    result = dict(features={}, field_masks={}, item_masks={})
    for name, shapes, packed in (
        ("features", CORE_SHAPES, features),
        ("field_masks", CORE_SHAPES, fields),
        ("item_masks", ITEM_SHAPES, items),
    ):
        start = 0
        for key, shape in shapes.items():
            count = int(np.prod(shape))
            result[name][key] = packed[..., start : start + count].reshape(
                (*packed.shape[:-1], *shape)
            )
            start += count
    return result
