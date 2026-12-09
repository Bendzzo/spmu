import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
GROUPS = ("Z", "O", "N", "F", "S")
GROUP_COLORS = {
    "Z": "#1f77b4",
    "O": "#2ca02c",
    "N": "#ff7f0e",
    "F": "#9467bd",
    "S": "#d62728",
}


def resolve_input_path(cli_path):
    if cli_path is not None:
        return cli_path
    candidates = (
        BASE_DIR.parent / "8" / "vystupy" / "eeg_merania.npz",
        BASE_DIR.parent / "6" / "vystupy" / "eeg_merania.npz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_eeg_archive(path):
    if not path.is_file():
        raise FileNotFoundError(f"Vstupný archív neexistuje: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def apply_fft(matrix, one_sided=True):
    data = np.asarray(matrix, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Očakáva sa 2D matica, prijatý tvar: {data.shape}")
    fft_fn = np.fft.rfft if one_sided else np.fft.fft
    rows = [np.abs(fft_fn(row)) for row in data]
    return np.vstack(rows)


def reduce_pca(matrix, n_components=0.95, standardize=True, return_model=False):
    data = np.asarray(matrix, dtype=np.float64)
    if standardize:
        data = StandardScaler().fit_transform(data)
    model = PCA(n_components=n_components)
    reduced = model.fit_transform(data)
    if return_model:
        return reduced, model
    return reduced


def reduce_centroid_projection(
    matrix,
    n_clusters=10,
    standardize=True,
    random_state=42,
    return_model=False,
):
    data = np.asarray(matrix, dtype=np.float64)
    if standardize:
        data = StandardScaler().fit_transform(data)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    distances = model.fit_transform(data)
    if return_model:
        return distances, model
    return distances


def process_signals(matrix, reduction_fn, one_sided=True, **reduction_kwargs):
    fft_matrix = apply_fft(matrix, one_sided=one_sided)
    return reduction_fn(fft_matrix, **reduction_kwargs)


def parse_pca_components(value):
    number = float(value)
    if number >= 1.0:
        if not number.is_integer():
            raise argparse.ArgumentTypeError("Počet komponentov >= 1 musí byť celé číslo.")
        return int(number)
    if number <= 0.0:
        raise argparse.ArgumentTypeError("Hodnota musí byť kladná.")
    return number


def save_and_verify_npz(payload, output_path):
    np.savez_compressed(output_path, **payload)
    with np.load(output_path, allow_pickle=False) as loaded:
        if set(loaded.files) != set(payload.keys()):
            raise ValueError("Kľúče v uloženom NPZ sa nezhodujú.")
        for key, expected in payload.items():
            actual = loaded[key]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"Nezhoda v poli '{key}' po opätovnom načítaní.")


def plot_overview(
    fft_matrix,
    frequencies_hz,
    groups,
    pca_reduced,
    pca_model,
    centroid_reduced,
    output_path,
    show=True,
):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")

    ax_fft = axes[0, 0]
    for group in GROUPS:
        mask = groups == group
        if np.any(mask):
            ax_fft.plot(
                frequencies_hz,
                fft_matrix[mask].mean(axis=0),
                label=group,
                color=GROUP_COLORS[group],
                linewidth=1.4 if group == "S" else 1.0,
            )
    ax_fft.set_title("Priemerné amplitúdové spektrum (FFT) podľa skupín")
    ax_fft.set_xlabel("Frekvencia [Hz]")
    ax_fft.set_ylabel("Amplitúda |X(f)|")
    ax_fft.set_xlim(0, frequencies_hz[-1])
    ax_fft.grid(alpha=0.25)
    ax_fft.legend()

    ax_var = axes[0, 1]
    if pca_model is not None:
        cumulative = np.cumsum(pca_model.explained_variance_ratio_)
        comp_idx = np.arange(1, cumulative.size + 1)
        ax_var.plot(comp_idx, cumulative * 100.0, color="#1f618d", linewidth=1.6)
        ax_var.axhline(95.0, color="#c0392b", linestyle="--", linewidth=1.0, label="95 %")
        ax_var.set_title(f"PCA kumulatívna vysvetlená variancia ({cumulative.size} HK)")
        ax_var.set_xlabel("Počet hlavných komponentov")
        ax_var.set_ylabel("Vysvetlená variancia [%]")
        ax_var.set_ylim(0, 102)
        ax_var.grid(alpha=0.25)
        ax_var.legend()
    else:
        ax_var.set_visible(False)

    ax_pca = axes[1, 0]
    if pca_reduced is not None and pca_reduced.shape[1] >= 2:
        for group in GROUPS:
            mask = groups == group
            if np.any(mask):
                ax_pca.scatter(
                    pca_reduced[mask, 0],
                    pca_reduced[mask, 1],
                    s=18,
                    alpha=0.75,
                    label=group,
                    color=GROUP_COLORS[group],
                )
        ax_pca.set_title("FFT + PCA (PC1 vs PC2)")
        ax_pca.set_xlabel("PC1")
        ax_pca.set_ylabel("PC2")
        ax_pca.grid(alpha=0.25)
        ax_pca.legend()
    else:
        ax_pca.set_visible(False)

    ax_cent = axes[1, 1]
    if centroid_reduced is not None:
        present_groups = [g for g in GROUPS if np.any(groups == g)]
        mean_distances = np.vstack(
            [centroid_reduced[groups == g].mean(axis=0) for g in present_groups]
        )
        image = ax_cent.imshow(mean_distances, aspect="auto", cmap="viridis")
        ax_cent.set_title(
            f"FFT + Centroid Projection (priemerné vzdialenosti k {centroid_reduced.shape[1]} centrám)"
        )
        ax_cent.set_xlabel("Index centra zhluku")
        ax_cent.set_ylabel("Skupina")
        ax_cent.set_xticks(np.arange(centroid_reduced.shape[1]))
        ax_cent.set_yticks(np.arange(len(present_groups)))
        ax_cent.set_yticklabels(present_groups)
        fig.colorbar(image, ax=ax_cent, label="Euklidovská vzdialenosť")
    else:
        ax_cent.set_visible(False)

    fig.suptitle("Predspracovanie EEG signálov: FFT + dimenzionálna redukcia", fontsize=14)
    fig.savefig(output_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "vystupy")
    parser.add_argument("--method", choices=("both", "pca", "centroid"), default="both")
    parser.add_argument("--pca-components", type=parse_pca_components, default=0.95)
    parser.add_argument("--n-clusters", type=int, default=10)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    archive = load_eeg_archive(input_path)
    signals = archive["signals"]
    groups = archive["groups"]
    fs = float(archive["sampling_rate_hz"])

    fft_matrix = apply_fft(signals, one_sided=True)
    frequencies_hz = np.fft.rfftfreq(signals.shape[1], d=1.0 / fs)

    payload = {
        "fft_matrix": fft_matrix,
        "frequencies_hz": frequencies_hz,
        "groups": groups,
        "filenames": archive["filenames"],
        "is_seizure": archive["is_seizure"],
        "sampling_rate_hz": archive["sampling_rate_hz"],
    }

    lines = [
        f"Vstupný archív: {input_path.resolve()}",
        f"Pôvodná matica signálov: {signals.shape}",
        f"FFT matica (amplitúdové spektrum, jednostranné): {fft_matrix.shape}",
        f"Frekvenčný rozsah: {frequencies_hz[0]:.2f} Hz až {frequencies_hz[-1]:.2f} Hz",
    ]

    pca_reduced = None
    pca_model = None
    if args.method in ("both", "pca"):
        pca_reduced, pca_model = process_signals(
            signals,
            reduce_pca,
            n_components=args.pca_components,
            return_model=True,
        )
        payload["pca_reduced"] = pca_reduced
        payload["pca_explained_variance_ratio"] = pca_model.explained_variance_ratio_
        total_var = float(pca_model.explained_variance_ratio_.sum()) * 100.0
        lines.append(
            f"FFT + PCA (n_components={args.pca_components}): "
            f"tvar {pca_reduced.shape}, vysvetlená variancia {total_var:.2f} %"
        )

    centroid_reduced = None
    if args.method in ("both", "centroid"):
        centroid_reduced, kmeans_model = process_signals(
            signals,
            reduce_centroid_projection,
            n_clusters=args.n_clusters,
            return_model=True,
        )
        payload["centroid_reduced"] = centroid_reduced
        payload["cluster_labels"] = kmeans_model.labels_
        lines.append(
            f"FFT + Centroid Projection (n_clusters={args.n_clusters}): "
            f"tvar {centroid_reduced.shape}, inercia {kmeans_model.inertia_:.2f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_npz = args.output_dir / "predspracovane_eeg.npz"
    save_and_verify_npz(payload, output_npz)

    summary = "\n".join(lines) + "\n"
    (args.output_dir / "zhrnutie.txt").write_text(summary, encoding="utf-8")

    plot_overview(
        fft_matrix=fft_matrix,
        frequencies_hz=frequencies_hz,
        groups=groups,
        pca_reduced=pca_reduced,
        pca_model=pca_model,
        centroid_reduced=centroid_reduced,
        output_path=args.output_dir / "prehlad_predspracovania.png",
        show=not args.no_show,
    )

    print(summary)
    print(f"Výstupy uložené v: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
