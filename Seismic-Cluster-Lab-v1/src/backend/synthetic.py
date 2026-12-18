"""Synthetic seismogram generation from LAS impedance and OWT time-depth data."""

from pathlib import Path

import numpy as np

from backend.project_io import ProjectData


def _ormsby(frequencies, dt_s, length_ms, phase_deg):
    f1, f2, f3, f4 = frequencies
    if not (0 <= f1 < f2 < f3 < f4):
        raise ValueError("Частоты Ormsby должны возрастать: f1 < f2 < f3 < f4")
    n = max(3, int(length_ms / 1000 / dt_s))
    if n % 2 == 0:
        n += 1
    fine_dt = 0.0005
    nfft = 2 ** int(np.ceil(np.log2(n * 4)))
    freq = np.abs(np.fft.fftfreq(nfft, d=fine_dt))
    spec = np.zeros(nfft)
    a = (freq > f1) & (freq <= f2)
    b = (freq > f2) & (freq <= f3)
    c = (freq > f3) & (freq < f4)
    spec[a] = (freq[a] - f1) / (f2 - f1)
    spec[b] = 1
    spec[c] = 1 - (freq[c] - f3) / (f4 - f3)
    wave = np.fft.fftshift(np.fft.ifft(spec).real)
    mid = nfft // 2
    wave = wave[mid - n // 2:mid + n // 2 + 1] * np.hanning(n)
    if phase_deg:
        scipy_signal = __import__("scipy.signal", fromlist=["hilbert"])
        wave = np.real(scipy_signal.hilbert(wave) * np.exp(1j * np.deg2rad(phase_deg)))
    peak = np.max(np.abs(wave))
    return wave / peak if peak else wave


def _make_trace(depth, ai, md_owt, owt, dt_ms, wavelet_time, wavelet_amp, params):
    depth, ai = np.asarray(depth), np.asarray(ai)
    md_owt, owt = np.asarray(md_owt), np.asarray(owt)
    if len(depth) < 2 or len(md_owt) < 2:
        raise ValueError("Недостаточно точек для расчёта синтетики")
    fine_s = 0.0005
    twt_s = 2 * np.interp(depth, md_owt, owt) / 1000
    t0 = np.floor(twt_s[0] / fine_s) * fine_s
    t1 = np.ceil(twt_s[-1] / fine_s) * fine_s
    bins = np.rint((twt_s - t0) / fine_s).astype(int)
    sums = np.bincount(bins, weights=ai)
    counts = np.bincount(bins)
    valid = counts > 0
    ai_reg = np.interp(np.arange(len(counts)), np.flatnonzero(valid), sums[valid] / counts[valid])
    t_samples = t0 + np.arange(len(ai_reg)) * fine_s
    reflection_t = (t_samples[1:] + t_samples[:-1]) / 2
    r = np.diff(ai_reg) / np.maximum(ai_reg[1:] + ai_reg[:-1], 1e-12)
    if wavelet_amp is not None and wavelet_time is not None:
        source_t = np.asarray(wavelet_time, dtype=float) / 1000
        if source_t[0] >= 0 and source_t[-1] > 0:
            source_t = source_t - (source_t[0] + source_t[-1]) / 2
        wt = np.arange(source_t[0], source_t[-1] + fine_s / 2, fine_s)
        wave = np.interp(wt, source_t, wavelet_amp, left=0, right=0)
    else:
        wave = _ormsby(params["frequencies"], fine_s, params["length_ms"], params["phase_deg"])
    pad = len(wave) // 2
    r_pad = np.diff(np.pad(ai_reg, (pad, pad), mode="edge"))
    impedance = np.pad(ai_reg, (pad, pad), mode="edge")
    r_pad = np.diff(impedance) / np.maximum(impedance[1:] + impedance[:-1], 1e-12)
    scipy_signal = __import__("scipy.signal", fromlist=["convolve"])
    synthetic = scipy_signal.convolve(r_pad, wave, mode="same")[pad:pad + len(r)]
    fine_time = reflection_t[:len(synthetic)]
    step = dt_ms / 1000
    start = np.floor(fine_time[0] / step) * step
    end = np.ceil(fine_time[-1] / step) * step
    grid = np.arange(start, end + step / 2, step)
    return grid, np.interp(grid, fine_time, synthetic), wt if 'wt' in locals() else np.arange(len(wave)) * fine_s, wave


def generate_synthetics(data: ProjectData, params: dict, output_dir: str) -> dict:
    """Generate one time-aligned text trace per LAS file; return status/paths."""
    out = Path(output_dir) / "output_traces"
    out.mkdir(parents=True, exist_ok=True)
    dt_ms = float(params["dt_ms"])
    traces = []
    for name, depth, ai in data.wells:
        if data.incl_md is not None and data.incl_tvd is not None:
            depth = np.interp(depth, data.incl_md, data.incl_tvd)
            owt_depth = np.interp(data.md_owt, data.incl_md, data.incl_tvd)
        else:
            owt_depth = data.md_owt
        times, amplitudes, _, _ = _make_trace(
            depth, ai, owt_depth, data.owt_ms, dt_ms,
            data.wavelet_time_ms, data.wavelet_amp, params,
        )
        traces.append((name, times * 1000, amplitudes))
    scale = 1.0
    if traces:
        cube_rms = float(np.sqrt(np.mean(np.square(data.cube))))
        syn_values = np.concatenate([amp for _, _, amp in traces])
        syn_rms = float(np.sqrt(np.mean(np.square(syn_values))))
        if syn_rms > 1e-12 and cube_rms > 0:
            scale = cube_rms / syn_rms
    # A single correlation-derived shift/polarity is calibrated against trace 0, as in the notebook.
    shift_ms, polarity = 0.0, 1
    if params.get("apply_time_shift") and traces:
        name, times, amp = traces[0]
        dt = data.dt_ms
        trace = data.cube[0]
        real_t = data.start_ms + np.arange(len(trace)) * dt
        grid = np.arange(max(real_t[0], times[0]), min(real_t[-1], times[-1]) + dt / 2, dt)
        if len(grid) >= 3:
            real = np.interp(grid, real_t, trace)
            synth = np.interp(grid, times, amp)
            real = (real - real.mean()) / (real.std() + 1e-12)
            synth = (synth - synth.mean()) / (synth.std() + 1e-12)
            corr = np.correlate(synth, real, mode="full")
            lags = np.arange(-len(real) + 1, len(real))
            limit = int(float(params["max_lag_ms"]) / dt)
            valid = (lags >= -limit) & (lags <= limit)
            peak = np.flatnonzero(valid)[np.argmax(np.abs(corr[valid]))]
            shift_ms = float(lags[peak] * dt)
            polarity = 1 if corr[peak] >= 0 else -1
    paths = []
    trace_times = {}
    for name, times, amp in traces:
        destination = out / f"{Path(name).stem}.txt"
        shifted_times = times + shift_ms
        shifted_amplitudes = amp * scale * polarity
        np.savetxt(destination, np.column_stack((shifted_times, shifted_amplitudes)),
                   fmt="%.6f", header="Time(ms) Amplitude", comments="# ")
        paths.append(str(destination))
        trace_times[name] = (shifted_times, shifted_amplitudes)
    return {"files": paths, "traces": trace_times, "count": len(paths), "scale": scale,
            "shift_ms": shift_ms, "polarity": polarity, "output_dir": str(out)}


def create_synthetic_previews(data: ProjectData, params: dict, result: dict) -> dict[str, bytes]:
    """Render the notebook's five-track synthetic-seismogram panel for every well."""
    from io import BytesIO

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    previews = {}
    for name, depth, ai in data.wells:
        depth = np.asarray(depth, dtype=float)
        ai = np.asarray(ai, dtype=float)
        if data.incl_md is not None and data.incl_tvd is not None:
            depth = np.interp(depth, data.incl_md, data.incl_tvd)
            owt_depth = np.interp(data.md_owt, data.incl_md, data.incl_tvd)
            depth_label = "TVD"
        else:
            owt_depth = data.md_owt
            depth_label = "MD"

        depth_mid = (depth[1:] + depth[:-1]) / 2.0
        reflection = np.diff(ai) / np.maximum(ai[1:] + ai[:-1], 1e-12)
        reflection_time_ms = 2.0 * np.interp(depth_mid, owt_depth, data.owt_ms)
        synthetic_time_ms, synthetic_amp = result["traces"][name]
        _, _, wavelet_time, wavelet_amp = _make_trace(
            depth, ai, owt_depth, data.owt_ms, float(params["dt_ms"]),
            data.wavelet_time_ms, data.wavelet_amp, params,
        )
        synthetic_depth = np.interp(
            synthetic_time_ms,
            reflection_time_ms,
            depth_mid,
            left=depth_mid[0],
            right=depth_mid[-1],
        )

        figure = plt.figure(figsize=(15, 11), constrained_layout=True)
        grid = figure.add_gridspec(2, 4, height_ratios=[4, 1])
        axis_ai = figure.add_subplot(grid[0, 0])
        axis_reflection = figure.add_subplot(grid[0, 1], sharey=axis_ai)
        axis_twt = figure.add_subplot(grid[0, 2], sharey=axis_ai)
        axis_synthetic = figure.add_subplot(grid[0, 3], sharey=axis_ai)
        axis_wavelet = figure.add_subplot(grid[1, :])

        axis_ai.plot(ai, depth, color="blue", linewidth=1.5)
        axis_ai.set(title="Акустический импеданс", xlabel="AI", ylabel=f"{depth_label}, м")
        axis_reflection.plot(reflection, depth_mid, color="black", linewidth=1)
        axis_reflection.axvline(0, color="gray", linestyle="--", alpha=0.7)
        axis_reflection.set(title="Коэффициенты отражения", xlabel="R")
        axis_twt.plot(reflection_time_ms, depth_mid, color="purple", linewidth=1.5)
        axis_twt.set(title="Время пробега (TWT)", xlabel="TWT, мс")
        axis_synthetic.plot(synthetic_amp, synthetic_depth, color="green", linewidth=1.2)
        axis_synthetic.fill_betweenx(synthetic_depth, 0, synthetic_amp,
                                     where=synthetic_amp >= 0, color="green", alpha=0.25)
        axis_synthetic.fill_betweenx(synthetic_depth, 0, synthetic_amp,
                                     where=synthetic_amp < 0, color="crimson", alpha=0.2)
        axis_synthetic.axvline(0, color="gray", linestyle="--", alpha=0.7)
        axis_synthetic.set(title="Синтетическая трасса", xlabel="Амплитуда")
        axis_ai.invert_yaxis()
        for axis in (axis_ai, axis_reflection, axis_twt, axis_synthetic):
            axis.grid(True, alpha=0.3, linestyle="--")
        for axis in (axis_reflection, axis_twt, axis_synthetic):
            axis.tick_params(labelleft=False)
        wavelet_time_ms = wavelet_time * 1000.0
        axis_wavelet.plot(wavelet_time_ms, wavelet_amp, color="red", linewidth=1.5)
        axis_wavelet.fill_between(wavelet_time_ms, 0, wavelet_amp, color="red", alpha=0.2)
        axis_wavelet.axhline(0, color="gray", linestyle="--", alpha=0.7)
        axis_wavelet.set(title="Загруженный wavelet" if data.wavelet_amp is not None else "Импульс Ормсби",
                         xlabel="Время, мс", ylabel="Амплитуда")
        axis_wavelet.grid(True, alpha=0.3, linestyle="--")
        figure.suptitle(f"Синтетический планшет — {name} ({depth_label})", weight="bold")
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=110)
        plt.close(figure)
        previews[name] = buffer.getvalue()
    return previews
