"""Share vision-encoder features within evaluation batches and repeated replays.

The generation and batched replay callers still run the original language
decoder for every question. Reuse preserves input image order and any
encoder-specific outputs, such as Qwen3-VL's DeepStack tensors.
"""

from contextlib import contextmanager
from functools import wraps
from os import PathLike, fspath

import torch


_GRID_MODELS = {"qwen3_vl", "llavaonevision1_5"}
_SUPPORTED_MODELS = _GRID_MODELS | {"llava"}
_MISSING = object()


@contextmanager
def _replace_image_encoder(model, replace):
    original = vars(model).get("get_image_features", _MISSING)
    model.get_image_features = replace(model.get_image_features)
    try:
        yield
    finally:
        if original is _MISSING:
            del model.get_image_features
        else:
            model.get_image_features = original


def _same_tensor(first, second):
    if first.shape != second.shape or first.dtype != second.dtype or first.device != second.device:
        return False
    return torch.equal(first, second)


def _duplicate_pixels(pixels, first_indices, inverse):
    comparisons = []
    for current, previous in enumerate(inverse):
        source = first_indices[previous]
        if current != source:
            if pixels[current].shape != pixels[source].shape:
                return False
            comparisons.append((pixels[current] == pixels[source]).all())
    return not comparisons or bool(torch.stack(comparisons).all())


@contextmanager
def deduplicate_vision(wrapper, images):
    """Encode matching path, pixel, and grid requests once per inference batch.

    The encoder is replaced only inside this context. OneVision uses an
    independent encoder call for every unique image so later batch entries
    preserve the checkpoint's single-image feature layout.
    """
    model = wrapper.model.model
    model_type = wrapper.model.config.model_type
    if (model_type not in _SUPPORTED_MODELS or wrapper.model.training
            or any(not isinstance(image, (str, PathLike)) for image in images)):
        yield
        return

    unique = {}
    first_indices = []
    inverse = []
    for index, image in enumerate(images):
        path = fspath(image)
        if path not in unique:
            unique[path] = len(first_indices)
            first_indices.append(index)
        inverse.append(unique[path])
    onevision = model_type == "llavaonevision1_5"
    if len(inverse) < 2 or (not onevision and len(first_indices) == len(inverse)):
        yield
        return

    def replace_grid_encoder(original):
        @wraps(original)
        def encode(pixel_values, image_grid_thw=None):
            if image_grid_thw is None or len(image_grid_thw) != len(inverse) or torch.is_grad_enabled():
                return original(pixel_values, image_grid_thw)
            grids = image_grid_thw.tolist()
            patch_counts = [time * height * width for time, height, width in grids]
            if sum(patch_counts) != len(pixel_values):
                return original(pixel_values, image_grid_thw)
            pixels = pixel_values.split(patch_counts)
            same_images = all(grid == grids[first_indices[inverse[i]]] for i, grid in enumerate(grids))
            same_images = same_images and _duplicate_pixels(pixels, first_indices, inverse)
            if onevision:
                # The published Rice encoder strips CLS tokens with pre-insertion
                # offsets. Keep each vision call image-local, including unique paths.
                keep = first_indices if same_images else range(len(grids))
                order = inverse if same_images else range(len(grids))
                features = [original(pixels[i], image_grid_thw[i:i + 1]) for i in keep]
                return torch.cat([features[i] for i in order])
            if not same_images:
                return original(pixel_values, image_grid_thw)

            reduced = original(torch.cat([pixels[i] for i in first_indices]),
                               image_grid_thw[first_indices])
            merge_area = model.visual.spatial_merge_size**2
            token_counts = [patch_counts[i] // merge_area for i in first_indices]

            def expand(tokens):
                chunks = tokens.split(token_counts)
                return torch.cat([chunks[i] for i in inverse])

            features, deepstack = reduced
            return tuple(features[i] for i in inverse), [expand(layer) for layer in deepstack]

        return encode

    def replace_llava_encoder(original):
        @wraps(original)
        def encode(pixel_values, *args, **kwargs):
            if (pixel_values.ndim != 4 or len(pixel_values) != len(inverse)
                    or kwargs.get("image_sizes") is not None or torch.is_grad_enabled()
                    or not _duplicate_pixels(pixel_values, first_indices, inverse)):
                return original(pixel_values, *args, **kwargs)
            reduced = original(pixel_values[first_indices], *args, **kwargs)
            return type(reduced)(reduced[i] for i in inverse)

        return encode

    replace = replace_grid_encoder if model_type in _GRID_MODELS else replace_llava_encoder
    with _replace_image_encoder(model, replace):
        yield


class VisionRepeatCache:
    """Retain only the most recent single-image encoding for serial replays.

    This caller-owned cache keeps vision features and their input tensors.
    Every replay recomputes all language-decoder states for its own prompt.
    """

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.path = None
        self.pixels = None
        self.grid = None
        self.call_options = None
        self.features = None

    @contextmanager
    def __call__(self, image):
        wrapper = self.wrapper
        model_type = wrapper.model.config.model_type
        if (model_type not in _SUPPORTED_MODELS or wrapper.model.training
                or not isinstance(image, (str, PathLike))):
            yield
            return
        path = fspath(image)
        if path != self.path:
            self.path = path
            self.pixels = self.grid = self.call_options = self.features = None

        def replace(original):
            @wraps(original)
            def encode(pixel_values, *args, **kwargs):
                if torch.is_grad_enabled():
                    return original(pixel_values, *args, **kwargs)
                grid = None
                if model_type in _GRID_MODELS:
                    grid = args[0] if args else kwargs.get("image_grid_thw")
                    if grid is None or len(grid) != 1:
                        return original(pixel_values, *args, **kwargs)
                    options = ()
                else:
                    if len(pixel_values) != 1 or kwargs.get("image_sizes") is not None:
                        return original(pixel_values, *args, **kwargs)
                    options = (args, kwargs)

                if (self.pixels is not None and self.call_options == options
                        and (grid is None or _same_tensor(grid, self.grid))
                        and _same_tensor(pixel_values, self.pixels)):
                    return self.features
                self.features = original(pixel_values, *args, **kwargs)
                self.pixels = pixel_values.clone()
                self.grid = grid.clone() if grid is not None else None
                self.call_options = options
                return self.features

            return encode

        with _replace_image_encoder(wrapper.model.model, replace):
            yield
