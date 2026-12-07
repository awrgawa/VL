"""Offline GLSIM sweep over the Global / Local terms saved by evaluate.py.

``glsim_sweep*.npz`` holds, per object, ``G[text, image]`` and
``L[text, image]`` for every layer pair of the sweep range (k fixed to the
config's, shared with CLS), plus its label (1 = real, 0 = hallucinated) and
image id. GLSIM for a setting is ``w * G[t, i] + (1 - w) * L[t, i]``:
settings are chosen on one half of the images and reported on the other half.
"""

import hashlib

import numpy as np
from scipy.stats import rankdata

from util.measuring import get_measures

W_VALUES = np.round(np.linspace(0, 1, 11), 1)


def save(path, accumulators, layers, k):
    """Write the accumulated sweep terms (real objects first) to ``path``."""
    parts = {label: (accumulators.get(f"glsim_sweep_G_{label}", []),
                     accumulators.get(f"glsim_sweep_L_{label}", []),
                     accumulators.get(f"glsim_sweep_image_{label}", []))
             for label in ("true", "false")}
    if not parts["true"][0] or not parts["false"][0]:
        return False
    np.savez(
        path,
        G=np.concatenate([g.numpy() for label in ("true", "false") for g in parts[label][0]]),
        L=np.concatenate([l.numpy() for label in ("true", "false") for l in parts[label][1]]),
        label=np.array([1] * len(parts["true"][0]) + [0] * len(parts["false"][0]), dtype=np.int8),
        image_id=np.array([str(i) for label in ("true", "false") for i in parts[label][2]]),
        layers=np.array(layers),
        k=k,
    )
    return True


def load(paths):
    """Concatenate several sweep files (e.g. seeds) with the same grid."""
    files = [np.load(path) for path in paths]
    for f in files[1:]:
        assert np.array_equal(f["layers"], files[0]["layers"]), "different sweep layers"
        assert f["k"] == files[0]["k"], "different k"
    data = {key: np.concatenate([f[key] for f in files]) for key in ("G", "L", "label", "image_id")}
    data["layers"] = files[0]["layers"].tolist()
    data["k"] = int(files[0]["k"])
    return data


def tune_mask(image_ids):
    """Deterministic image-level half split: True = tuning half."""
    return np.array([int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 == 0 for i in image_ids])


def auroc(scores, labels):
    """AUROC of each column of ``scores`` (real objects positive), from ranks."""
    ranks = rankdata(scores, axis=0)
    positive = labels == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return (ranks[positive].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def glsim(data, t, i, w):
    return w * data["G"][:, t, i].astype(np.float32) + (1 - w) * data["L"][:, t, i].astype(np.float32)


def sweep(data, mask):
    """Tuning-half AUROC of every setting: array ``[text, image, w]``."""
    labels = data["label"][mask]
    G = data["G"][mask].astype(np.float32)
    L = data["L"][mask].astype(np.float32)
    n_layers = G.shape[1]
    result = np.zeros((n_layers, n_layers, len(W_VALUES)))
    for t in range(n_layers):
        for i in range(n_layers):
            scores = W_VALUES * G[:, t, i, None] + (1 - W_VALUES) * L[:, t, i, None]
            result[t, i] = auroc(scores, labels)
    return result


def _measures(data, mask, setting):
    scores = glsim(data, *setting)[mask]
    labels = data["label"][mask]
    return get_measures(scores[labels == 1], scores[labels == 0])


def report(data, current=None, heatmap_path=None):
    """Run the sweep and return the report lines.

    ``current`` is the current ``(text_layer, image_layer, w)``, reported on
    the test half when its layers lie in the grid.
    """
    layers = data["layers"]
    tune = tune_mask(data["image_id"])
    test = ~tune
    result = sweep(data, tune)
    order = np.argsort(result, axis=None)[::-1]

    def setting(flat_index):
        t, i, w = np.unravel_index(flat_index, result.shape)
        return t, i, W_VALUES[w]

    def describe(t, i, w):
        return f"text={layers[t]} image={layers[i]} w={w:g}"

    best = setting(order[0])
    lines = [f"[glsim sweep] k={data['k']} | objects: {tune.sum()} tune / {test.sum()} test "
             f"({len(set(data['image_id'][tune]))} / {len(set(data['image_id'][test]))} images)",
             "top 10 on the tuning half (AUROC):"]
    lines += [f"  {result.flat[index]:.4f}  {describe(*setting(index))}" for index in order[:10]]

    rows = [("chosen", best), ("chosen, w=1 (Global)", best[:2] + (1.0,)),
            ("chosen, w=0 (Local)", best[:2] + (0.0,))]
    if current is not None:
        text_layer, image_layer, w = current
        if text_layer in layers and image_layer in layers:
            rows.append(("current config", (layers.index(text_layer), layers.index(image_layer), w)))
    lines.append(f"test half: {'':<22} | {'AUROC':>8} | {'AUPR':>8} | {'FPR95':>8}")
    for name, row in rows:
        auroc_, aupr, fpr = _measures(data, test, row)
        lines.append(f"  {name:<30} | {auroc_:8.4f} | {aupr:8.4f} | {fpr:8.4f}   {describe(*row)}")

    t, i, w = best
    for name, index in (("text", t), ("image", i)):
        if index == 0:
            lines.append(f"warning: best {name} layer {layers[index]} is the lowest of the sweep range")
    lines.append(f"config: glsim_text_layer={layers[t]}, glsim_image_layer={layers[i]}, and --w {w:g}")

    if heatmap_path is not None:
        _plot_heatmap(result.max(axis=2), layers, heatmap_path)
    return lines


def _plot_heatmap(best_per_pair, layers, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(best_per_pair, origin="lower", cmap="viridis")
    ticks = range(0, len(layers), max(1, len(layers) // 12))
    ax.set_xticks(list(ticks), [layers[t] for t in ticks])
    ax.set_yticks(list(ticks), [layers[t] for t in ticks])
    ax.set_xlabel("image layer")
    ax.set_ylabel("text layer")
    ax.set_title("GLSIM: best tuning-half AUROC over w")
    fig.colorbar(image, ax=ax)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
