import argparse
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
GROUPS = ("Z", "O", "N", "F", "S")
GROUP_INFO = {
    "Z": "zdraví, otvorené oči",
    "O": "zdraví, zatvorené oči",
    "N": "mimo záchvatu, opačná hemisféra",
    "F": "mimo záchvatu, epileptogénna oblasť",
    "S": "počas epileptického záchvatu",
}
SAMPLING_RATE_HZ = 173.61


def resolve_data_dir(cli_path):
    if cli_path is not None:
        return cli_path
    local_dir = BASE_DIR / "EEG Records"
    if local_dir.is_dir():
        return local_dir
    shared_dir = BASE_DIR.parent / "6" / "EEG Records"
    if shared_dir.is_dir():
        return shared_dir
    return local_dir


def load_record(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError(f"Prázdny súbor: {path}")
    for line_no, line in enumerate(lines, start=1):
        if len(line.split()) != 1:
            raise ValueError(f"{path}, riadok {line_no}: neplatný formát riadku")
    values = np.loadtxt(lines, dtype=np.float64, ndmin=1)
    if not np.isfinite(values).all():
        raise ValueError(f"Chýbajúce alebo nekonečné hodnoty v súbore: {path}")
    return values


def build_eeg_dataset(data_dir):
    signals = []
    groups = []
    filenames = []

    for group in GROUPS:
        folder = data_dir / group
        if not folder.is_dir():
            raise FileNotFoundError(f"Chýba priečinok: {folder}")
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"),
            key=lambda p: p.name.lower(),
        )
        if not files:
            raise ValueError(f"Žiadne TXT súbory v priečinku: {folder}")
        for file_path in files:
            signals.append(load_record(file_path))
            groups.append(group)
            filenames.append(file_path.name)

    lengths = np.array([row.size for row in signals])
    unique_lengths, counts = np.unique(lengths, return_counts=True)
    if unique_lengths.size != 1:
        summary = dict(zip(unique_lengths.tolist(), counts.tolist()))
        raise ValueError(
            f"Rozdielne dĺžky meraní {summary}. "
            "Zvoľte spoločnú dĺžku (napr. orezanie na najkratší záznam)."
        )

    groups_arr = np.array(groups)
    return {
        "signals": np.vstack(signals),
        "groups": groups_arr,
        "filenames": np.array(filenames),
        "is_seizure": groups_arr == "S",
        "sampling_rate_hz": np.array(SAMPLING_RATE_HZ, dtype=np.float64),
    }


def save_and_verify_npz(dataset, output_path):
    np.savez_compressed(output_path, **dataset)
    with np.load(output_path, allow_pickle=False) as loaded:
        if set(loaded.files) != set(dataset.keys()):
            raise ValueError("Kľúče v načítanom NPZ sa nezhodujú.")
        for key, expected in dataset.items():
            actual = loaded[key]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"Nezhoda v poli '{key}' po opätovnom načítaní.")


def format_report(dataset):
    signals = dataset["signals"]
    groups = dataset["groups"]
    filenames = dataset["filenames"]
    fs = float(dataset["sampling_rate_hz"])

    lines = [
        f"Rozmery matice: {signals.shape}",
        f"Dátový typ: {signals.dtype}",
        f"Neplatné hodnoty (NaN/Inf): {int(np.count_nonzero(~np.isfinite(signals)))}",
        f"Vzorkovacia frekvencia: {fs} Hz",
        f"Trvanie záznamu: {signals.shape[1] / fs:.3f} s ({signals.shape[1]} vzoriek)",
        "Poradie skupín: " + ", ".join(GROUPS) + " (záchvatová skupina S na konci)",
        "",
        "Skupina | Počet | Riadky | Min | Max | Medián rozpätia (max-min)",
    ]

    for group in GROUPS:
        idx = np.flatnonzero(groups == group)
        subset = signals[idx]
        lines.append(
            f"{group} | {idx.size} | {idx[0]}-{idx[-1]} | "
            f"{subset.min():.0f} | {subset.max():.0f} | "
            f"{np.median(np.ptp(subset, axis=1)):.1f}  ({GROUP_INFO[group]})"
        )

    lines.extend(["", "Ukážkové merania v grafe (Súbor | Min | Max | Std):"])
    for group in GROUPS:
        idx = np.flatnonzero(groups == group)[0]
        row = signals[idx]
        lines.append(
            f"{filenames[idx]} | {row.min():.0f} | {row.max():.0f} | {row.std():.2f}"
        )

    return "\n".join(lines) + "\n"


def plot_signals(dataset, output_path, show=True):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    signals = dataset["signals"]
    groups = dataset["groups"]
    filenames = dataset["filenames"]
    fs = float(dataset["sampling_rate_hz"])
    time_s = np.arange(signals.shape[1]) / fs

    selected = [np.flatnonzero(groups == group)[0] for group in GROUPS]
    y_limit = max(1.0, float(np.abs(signals[selected]).max())) * 1.05

    fig, axes = plt.subplots(len(GROUPS), 2, figsize=(15, 12), sharey=True, layout="constrained")
    for row_idx, (group, sample_idx) in enumerate(zip(GROUPS, selected)):
        color = "#c0392b" if group == "S" else "#1f618d"
        for col_idx, ax in enumerate(axes[row_idx]):
            ax.plot(time_s, signals[sample_idx], linewidth=0.65, color=color)
            ax.set_ylim(-y_limit, y_limit)
            ax.set_xlim(0.0, time_s[-1] if col_idx == 0 else min(5.0, time_s[-1]))
            ax.set_title(
                f"{filenames[sample_idx]} ({group}: {GROUP_INFO[group]})"
                if col_idx == 0
                else f"{group}: prvých 5 s",
                fontsize=10,
            )
            ax.set_xlabel("Čas [s]")
            ax.grid(alpha=0.25)
        axes[row_idx, 0].set_ylabel("Amplitúda")

    fig.suptitle("Porovnanie EEG signálov (spoločná mierka amplitúdy)", fontsize=14)
    fig.savefig(output_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "vystupy")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    dataset = build_eeg_dataset(data_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.output_dir / "eeg_merania.npz"
    save_and_verify_npz(dataset, archive_path)

    report = format_report(dataset)
    (args.output_dir / "kontrola_dat.txt").write_text(report, encoding="utf-8")
    plot_signals(dataset, args.output_dir / "porovnanie_eeg.png", show=not args.no_show)

    print(report)
    print(f"Výstupy uložené v: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
