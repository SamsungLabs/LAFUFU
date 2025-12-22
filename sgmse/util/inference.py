from pathlib import PurePath

import torch
from torchaudio import load
import librosa
import numpy as np
import matplotlib.pyplot as plt

from pesq import pesq
from pystoi import stoi
from scipy.signal import resample

from .other import si_sdr, pad_spec
from ..data_module import load_audio

# Settings
SR = 16000 # PESQ sample rate
SNR = 0.5
N = 30
CORRECTOR_STEPS = 1


def calculate_pesq(x, y, x_sample_rate, y_sample_rate):
    """
    Calculates Perceptual Evaluation of Speech Quality (PESQ). If the audio doesn't match
    the 16kHZ sampling rate, audio is being resampled.

    Args:
        x: original audio
        y: enhanced audio
        x: original audio sample rate
        y: enhanced audio sample rate

    Returns:
        PESQ value

    """
    # downsample to 16kHz if the original sample rate is other than 16kHz
    if x_sample_rate > SR:
        x = resample(x, int(x.shape[0] * SR / x_sample_rate))
    elif x_sample_rate < SR:
        raise NotImplementedError(
                "Upsampling not implemented - x sample rate is smaller than 16kHz")
    if y_sample_rate > SR:
        y = resample(y, int(y.shape[0] * SR / y_sample_rate))
    elif y_sample_rate < SR:
        raise NotImplementedError(
                "Upsampling not implemented - y sample rate is smaller than 16kHz")

    return pesq(SR, x, y, "wb")

def evaluate_model(model, num_eval_files):
    device = model.device

    clean_files = model.data_module.valid_set.clean_files
    noisy_files = model.data_module.valid_set.noisy_files

    # Select test files uniformly accros validation files
    total_num_files = len(clean_files)
    indices = torch.linspace(0, total_num_files-1, num_eval_files, dtype=torch.int)
    clean_files = list(clean_files[i] for i in indices)
    noisy_files = list(noisy_files[i] for i in indices)

    _pesq = 0
    _si_sdr = 0
    _estoi = 0
    # iterate over files
    for (clean_file, noisy_file) in zip(clean_files, noisy_files):
        # Load wavs
        x, x_sr = load_audio(clean_file)
        y, y_sr = load_audio(noisy_file)
        T_orig = x.size(1)

        # Normalize per utterance
        norm_factor = y.abs().max()
        y = y / norm_factor

        # Prepare DNN input
        Y = torch.unsqueeze(model._forward_transform(model._stft(y.to(device))), 0)
        Y = pad_spec(Y)
        y = y * norm_factor

        # Reverse sampling
        sampler = model.get_pc_sampler(
            'reverse_diffusion', 'ald', Y.to(device), N=N,
            corrector_steps=CORRECTOR_STEPS, snr=SNR)
        sample, _ = sampler()

        x_hat = model.to_audio(sample.squeeze(), T_orig)
        x_hat = x_hat * norm_factor

        x_hat = x_hat.squeeze().cpu().numpy()
        x = x.squeeze().cpu().numpy()
        y = y.squeeze().cpu().numpy()

        _si_sdr += si_sdr(x, x_hat)
        _pesq += calculate_pesq(x, x_hat, x_sr, y_sr)
        _estoi += stoi(x, x_hat, x_sr, extended=True)

    return _pesq/num_eval_files, _si_sdr/num_eval_files, _estoi/num_eval_files


def get_latent_figure(latent):
    figure = plt.figure(figsize=(8,12))
    for i in range(latent.size(1)):
        ax = plt.subplot(latent.size(1), 1, i+1)
        plt.title(f"Channel: {i}")
        im = plt.imshow(latent[0, i, :, :], cmap="RdBu", vmin=-5, vmax=5, origin="lower")
        # colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("", rotation=-90, va="bottom")
        plt.xlabel("Time (latent domain)", fontsize="small")
        plt.ylabel("Frequency\n(latent domain)", fontsize="small")
    plt.tight_layout()
    return figure


def evaluate_model_ldm(model, num_eval_files):
    device = model.device

    clean_files = model.data_module.valid_set.clean_files
    noisy_files = model.data_module.valid_set.noisy_files

    # Select test files uniformly accros validation files
    total_num_files = len(clean_files)
    indices = torch.linspace(0, total_num_files-1, num_eval_files, dtype=torch.int)
    clean_files = list(clean_files[i] for i in indices)
    noisy_files = list(noisy_files[i] for i in indices)

    _pesq = 0
    _si_sdr = 0
    _estoi = 0
    fig_latent_in = None
    fig_latent_out = None
    fig_latent_target = None
    fig_latent_diff = None
    fig_spec = None
    fig_spec_clean = None
    x_audio = None
    y_audio = None
    x_hat_audio = None
    x_ae_hat_audio = None
    audio_sr = None
    # iterate over files
    for (clean_file, noisy_file) in zip(clean_files, noisy_files):
        # Load wavs
        x, x_sr = load_audio(clean_file)
        y, y_sr = load_audio(noisy_file)
        smaller_size = x.size()
        y = y[:, :smaller_size[1]]
        T_orig = x.size(1)

        # Normalize per utterance
        norm_factor_x = x.abs().max()
        x = x / norm_factor_x
        norm_factor_y = y.abs().max()
        y = y / norm_factor_y

        # Prepare DNN input
        Y = torch.unsqueeze(model._forward_transform(model._stft(y.to(device))), 0)
        y = y * norm_factor_y
        X = torch.unsqueeze(model._forward_transform(model._stft(x.to(device))), 0)
        x = x * norm_factor_y

        # Autoencoder - encoder
        z_x, _ = model._encoder_step(X.to(device))
        z_y, h_y = model._encoder_step(Y.to(device))

        if model.training_mode in ["diff", "ae_diff"]:
            # Reverse sampling
            sampler = model.get_pc_sampler(
                'reverse_diffusion', 'ald', z_y, N=N,
                corrector_steps=CORRECTOR_STEPS, snr=SNR)
            sample, _ = sampler()
        else: # model.training_mode == "ae"
            sample = z_y

        sample = sample / model.latent_scaling_factor

        # Autoencoder - plot latent figure and histograms
        if fig_latent_out is None:
            fig_latent_in = get_latent_figure(
                    (z_y / model.latent_scaling_factor).detach().cpu())
            fig_latent_out = get_latent_figure(sample.detach().cpu())

            # Get latent visualization for target
            fig_latent_target = get_latent_figure(z_x.detach().cpu())

            # Latent diff
            fig_latent_diff = get_latent_figure(sample.detach().cpu() - z_x.detach().cpu())

        # Autoencoder - decoder
        reconstruction = model.autoencoder.decode(sample, h_y)

        x_hat = model.to_audio(reconstruction.squeeze(), T_orig)
        x_hat = x_hat * norm_factor_y

        x_hat = x_hat.squeeze().cpu().numpy()
        x = x.squeeze().cpu().numpy()
        y = y.squeeze().cpu().numpy()

        # Plot spectrgrams
        if fig_spec is None:
            fig_spec = get_spectrograms_figure(x, y, x_sr, y_sr, x_hat,
                                               PurePath(clean_file).name,
                                               PurePath(noisy_file).name)
            x_audio = x
            y_audio = y
            x_hat_audio = np.clip(x_hat, -1, 1) # clip audio if amplitude is out of range
            audio_sr = y_sr

        # Autoencoder - decoder (on clean sample)
        reconstruction_x = model.autoencoder.decode(z_x, h_y)

        x_ae_hat = model.to_audio(reconstruction_x.squeeze(), T_orig)
        x_ae_hat = x_ae_hat * norm_factor_x

        x_ae_hat = x_ae_hat.squeeze().cpu().numpy()

        # Plot spectrgrams
        if fig_spec_clean is None:
            fig_spec_clean = get_spectrograms_figure(x, y, x_sr, y_sr, x_ae_hat,
                                               PurePath(clean_file).name,
                                               PurePath(noisy_file).name)
            x_ae_hat_audio = np.clip(x_ae_hat, -1, 1) # clip audio if amplitude is out of range

        _si_sdr += si_sdr(x, x_hat)
        _pesq += calculate_pesq(x, x_hat, x_sr, y_sr)
        _estoi += stoi(x, x_hat, x_sr, extended=True)

    return _pesq/num_eval_files, _si_sdr/num_eval_files, _estoi/num_eval_files, \
            fig_latent_in, fig_latent_out, fig_latent_target, fig_latent_diff, \
            fig_spec, fig_spec_clean, x_audio, y_audio, x_hat_audio, x_ae_hat_audio, audio_sr

def get_spectrograms_figure(x, y, x_sr, y_sr, enhanced, clean_filename, distorted_filename):
    def make_spec(audio, sr):
        spec = librosa.feature.melspectrogram(y=audio, sr=sr, fmax=sr/2)
        return librosa.power_to_db(np.abs(spec), ref=np.max)

    def add_plot(n, spec, sr, title, **kwargs):
        plt.subplot(4, 1, n)
        librosa.display.specshow(spec, sr=sr, fmax=sr/2, x_axis="time", y_axis="mel", **kwargs)
        plt.title(title)
        plt.colorbar()

    # Compute spectrograms
    clean_spec = make_spec(x, x_sr)
    distorted_spec = make_spec(y, y_sr)
    enhanced_spec = make_spec(enhanced, y_sr)
    diff_enhanced_clean = enhanced_spec - clean_spec

    # Plot spectrograms
    fig = plt.figure(figsize=(12, 9))

    add_plot(1, clean_spec, x_sr, f"clean: {clean_filename}", vmin=-80, vmax=0)
    add_plot(2, distorted_spec, y_sr, f"distorted: {distorted_filename}", vmin=-80, vmax=0)
    add_plot(3, enhanced_spec, y_sr, "enhanced", vmin=-80, vmax=0)
    add_plot(4, diff_enhanced_clean, y_sr, "enhanced - clean",
            cmap="RdBu", vmin=-80, vmax=80)

    plt.tight_layout()
    return fig
