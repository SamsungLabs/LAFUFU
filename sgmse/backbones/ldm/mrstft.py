import auraloss


# TODO parametrize multi resolution stft loss
def get_mrstft_loss(n_fft, hop_length):
    hop_sizes = []
    win_lengths = [32, 64, 128, 256, 512, 1024, 2048]
    for wl in win_lengths:
        hop_sizes.append(wl // 4)
    # add training resolution
    win_lengths.append(n_fft)
    hop_sizes.append(hop_length)
    return auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=win_lengths,
        hop_sizes=hop_sizes,
        win_lengths=win_lengths,
        sample_rate=48000,
    )
