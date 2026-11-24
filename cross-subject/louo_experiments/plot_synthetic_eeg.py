import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

RANDOM_SEED = 42
SAMPLE_RATE = 250
DURATION_SECONDS = 2.0
FREQUENCIES = np.array([10.0, 12.0, 15.0])
AMPLITUDES = np.array([np.sqrt(2), 1.0, 1.0])
CHANNEL_LABELS = [
    "Pz",
    "PO5",
    "PO3",
    "POz",
    "PO4",
    "PO6",
    "O1",
    "Oz",
    "O2",
]


def create_synthetic_eeg():
    rng = np.random.default_rng(RANDOM_SEED)
    time = np.arange(0, DURATION_SECONDS, 1 / SAMPLE_RATE)
    channel_gains = rng.uniform(0.8, 1.2, size=(len(CHANNEL_LABELS), 1))
    phases = rng.uniform(
        0,
        2 * np.pi,
        size=(len(CHANNEL_LABELS), len(FREQUENCIES)),
    )

    clean_signal = np.sum(
        channel_gains[:, :, None]
        * AMPLITUDES[None, :, None]
        * np.sin(
            2
            * np.pi
            * FREQUENCIES[None, :, None]
            * time[None, None, :]
            + phases[:, :, None]
        ),
        axis=1,
    )
    raw_signal = clean_signal + rng.normal(
        loc=0.0,
        scale=0.6,
        size=clean_signal.shape,
    )
    raw_signal -= raw_signal.mean(axis=-1, keepdims=True)
    return time, raw_signal


def apply_trained_cca_filters(raw_signal, trained_filters):
    trained_filters = np.asarray(np.real_if_close(trained_filters))
    expected_shape = (raw_signal.shape[0],)
    if trained_filters.ndim != 2 or trained_filters.shape[:1] != expected_shape:
        raise ValueError(
            "combinadores_x must have shape "
            f"({raw_signal.shape[0]}, n_filters), got "
            f"{trained_filters.shape}"
        )
    return trained_filters.T @ raw_signal


def fft_amplitude(signals):
    spectrum = (
        np.abs(np.fft.rfft(signals, axis=-1))
        / signals.shape[-1]
    )
    if signals.shape[-1] > 1:
        spectrum[..., 1:-1] *= 2

    frequencies = np.fft.rfftfreq(
        signals.shape[-1],
        d=1 / SAMPLE_RATE,
    )
    return frequencies, spectrum


def plot_raw_vs_cca(
    x_values,
    raw_values,
    cca_values,
    xlabel,
    ylabel,
    raw_title,
    cca_title,
    xlim,
    filter_labels,
):
    raw_colors = sns.color_palette("tab10", n_colors=len(CHANNEL_LABELS))
    cca_colors = sns.color_palette("tab10", n_colors=len(filter_labels))
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4.5),
        sharex=True,
        squeeze=False,
        dpi=300,
    )
    raw_axis, cca_axis = axes[0]

    for index, label in enumerate(CHANNEL_LABELS):
        raw_axis.plot(
            x_values,
            raw_values[index],
            color=raw_colors[index],
            linewidth=1.0,
            label=label,
        )

    for index, label in enumerate(filter_labels):
        cca_axis.plot(
            x_values,
            cca_values[index],
            color=cca_colors[index],
            linewidth=1.0,
            label=label,
        )

    for axis in (raw_axis, cca_axis):
        axis.set_xlim(*xlim)
        axis.set_xlabel(xlabel)
        axis.grid(True, alpha=0.25)

    raw_axis.set_ylabel(ylabel)
    raw_axis.set_title(raw_title, fontweight="bold")
    cca_axis.set_title(cca_title, fontweight="bold")
    raw_axis.legend(
        title="Channels",
        frameon=False,
        fontsize=8,
        ncol=3,
        loc="upper right",
    )
    cca_axis.legend(
        title="Projections",
        frameon=False,
        fontsize=8,
        loc="upper right",
    )
    figure.tight_layout(w_pad=1.5)
    return figure, axes


def main(trained_filters, trained_filter_frequencies):
    sns.set_theme(style="white", context="notebook")
    time, raw_signal = create_synthetic_eeg()
    trained_filter_frequencies = np.asarray(trained_filter_frequencies)
    if trained_filters.shape[1] != trained_filter_frequencies.size:
        raise ValueError(
            "The number of columns in combinadores_x must match "
            "the number of values in bci_frequencies"
        )

    cca_signal = apply_trained_cca_filters(raw_signal, trained_filters)
    filter_labels = [
        rf"$X^TW_{{{frequency:g}\,Hz}}$"
        for frequency in trained_filter_frequencies
    ]
    fft_frequencies, raw_spectrum = fft_amplitude(raw_signal)
    _, cca_spectrum = fft_amplitude(cca_signal)

    _, time_axes = plot_raw_vs_cca(
        time * 1000,
        raw_signal,
        cca_signal,
        xlabel="Time (ms)",
        ylabel="Amplitude",
        raw_title="Synthetic EEG channels (raw signals)",
        cca_title=r"Synthetic CCA projections ($X^TW_{x_m}$)",
        xlim=(0, DURATION_SECONDS * 1000),
        filter_labels=filter_labels,
    )
    for axis in time_axes[0]:
        axis.axhline(0, color="#8c8c8c", linewidth=0.6)
    plt.show()

    _, frequency_axes = plot_raw_vs_cca(
        fft_frequencies,
        raw_spectrum,
        cca_spectrum,
        xlabel="Frequency (Hz)",
        ylabel="FFT magnitude",
        raw_title="FFT synthetic EEG channels (raw signals)",
        cca_title=r"FFT synthetic CCA projections ($X^TW_{x_m}$)",
        xlim=(0, 80),
        filter_labels=filter_labels,
    )
    for axis in frequency_axes[0]:
        for frequency in FREQUENCIES:
            axis.axvline(
                frequency,
                color="#1f5f8b",
                linestyle="--",
                linewidth=1.0,
                alpha=0.8,
            )
    plt.show()

    print("Synthetic raw shape:", raw_signal.shape)
    print("Training filters shape:", trained_filters.shape)
    print("Synthetic CCA projections shape:", cca_signal.shape)


if __name__ == "__main__":
    notebook_globals = globals()
    required_names = {"combinadores_x", "bci_frequencies"}
    missing_names = required_names - notebook_globals.keys()
    if missing_names:
        raise RuntimeError(
            "Run the notebook training-filter cell first so "
            f"{', '.join(sorted(missing_names))} are available."
        )
    main(
        notebook_globals["combinadores_x"],
        notebook_globals["bci_frequencies"],
    )
