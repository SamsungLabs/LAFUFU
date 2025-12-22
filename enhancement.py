import glob
from argparse import ArgumentParser
from os.path import join
from pathlib import Path
from statistics import mean, stdev

from librosa import resample
import torch
from soundfile import write
from torchaudio import load
from tqdm import tqdm

from sgmse.model import ScoreModel
from sgmse.latent_model import LatentScoreModel
from sgmse.util.other import ensure_dir

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument(
            "--test_dir", type=str,
            required=True,
            help='Directory containing the test data (must have subdirectory noisy/)')
    parser.add_argument(
            "--format", type=str,
            choices=("default", "list", "list_path"),
            default="default",
            help="Read file paths according to file naming format.")
    parser.add_argument(
            "--enhanced_dir", type=str,
            required=True,
            help='Directory containing the enhanced data')
    parser.add_argument(
            "--ckpt", type=str,
            help='Path to model checkpoint.')
    parser.add_argument(
            "--sampler_type", type=str,
            choices=("pc", "ode"),
            default="pc",
            help="Specify the sampler type")
    parser.add_argument(
            "--predictor", type=str,
            default="reverse_diffusion",
            help="Predictor class for the PC sampler.")
    parser.add_argument(
            "--corrector", type=str,
            choices=("ald", "langevin", "none"),
            default="ald",
            help="Corrector class for the PC sampler.")
    parser.add_argument(
            "--corrector_steps", type=int,
            default=1,
            help="Number of corrector steps")
    parser.add_argument(
            "--eps", type=float,
            default=3e-2,
            help="Epsilon value.")
    parser.add_argument(
            "--snr", type=float,
            default=0.5,
            help="SNR value for (annealed) Langevin dynmaics.")
    parser.add_argument(
            "--atol", type=float,
            default=1e-5,
            help="Absolute tolerance for the ODE sampler")
    parser.add_argument(
            "--rtol", type=float,
            default=1e-5,
            help="Relative tolerance for the ODE sampler")
    parser.add_argument(
            "--N", type=int,
            default=30,
            help="Number of reverse steps")
    parser.add_argument(
            "--accelerator", type=str,
            default="cuda",
            help="Supports passing different accelerator types.")
    parser.add_argument(
            "--redo_existing", default=False,
            action="store_true",
            help="Enhances already existing enhanced files.")
    parser.add_argument("--latent", action='store_true',
            help="Use latent score model.")
    parser.add_argument(
            "--latent_mode", type=str,
            choices=("ae_diff", "ae"),
            default="ae_diff",
            help="Latent inference mode, either only autoencoder (ae)"
                 "or autoencoder with diffusion (ae_diff)")
    parser.add_argument(
            "--sr", type=int,
            default=48000,
            help="Sampling rate that should be used with the model.")
    args = parser.parse_args()
    device = torch.device(args.accelerator)

    checkpoint_file = args.ckpt

    target_dir = args.enhanced_dir
    ensure_dir(target_dir)

    # Settings
    target_sr = args.sr
    N = args.N

    # Load score model
    if args.latent:
        model = LatentScoreModel.load_from_checkpoint(
                    checkpoint_file, base_dir='', batch_size=16,
                    num_workers=0, kwargs=dict(gpu=False))
    else:
        model = ScoreModel.load_from_checkpoint(
                    checkpoint_file, base_dir='', batch_size=16,
                    num_workers=0, kwargs=dict(gpu=False))
    model.eval(no_ema=False)
    model.to(device)

    if args.format == "default":
        noisy_dir = join(args.test_dir, 'noisy/')
        noisy_files = sorted(glob.glob('{}/*.wav'.format(noisy_dir)))
    elif args.format == "list":
        with open(join(args.test_dir, "test.distorted.list"),
                  'r', encoding='utf-8') as fp:
            noisy_files = fp.readlines()
        noisy_files = [filename.strip() for filename in noisy_files]
    elif args.format == "list_path":
        with open(args.test_dir, 'r', encoding='utf-8') as fp:
            noisy_files = fp.readlines()
        noisy_files = [filename.strip() for filename in noisy_files]
    else:
        raise ValueError(f"Unsupported test data format input: {args.format}")

    nfes = []
    rtfs = []
    for noisy_file in tqdm(noisy_files):
        filename = noisy_file.split('/')[-1]
        dataset_name = Path(noisy_file).parent.name
        ensure_dir(join(target_dir, dataset_name))
        filename_save_path = join(target_dir, dataset_name, filename)
        if not args.redo_existing and Path(filename_save_path).exists():
            continue

        # Load wav
        y, sr = load(noisy_file)

        # Resample if necessary
        if sr != target_sr:
            y = torch.tensor(resample(y.numpy(), orig_sr=sr, target_sr=target_sr))

        # Enhance
        x_hat, nfe, rtf = model.enhance(y, timeit=True,
                    sampler_type=args.sampler_type, predictor=args.predictor,
                    corrector=args.corrector, corrector_steps=args.corrector_steps,
                    N=N, eps=args.eps, snr=args.snr, atol=args.atol, rtol=args.rtol,
                    mode=args.latent_mode)
        nfes.append(nfe)
        rtfs.append(rtf)

        # Write enhanced wav file
        write(filename_save_path, x_hat, target_sr)
    nfe = mean(nfes) if nfes else -1
    rtf_mean = mean(rtfs) if rtfs else -1
    rtf_std = stdev(rtfs) if len(rtfs) > 1 else 0
    print(f"rtf: {rtf_mean:.3f} (+/- {rtf_std:.3f})")

    # Save enhancment settings
    text_file = join(target_dir, "settings.txt")
    with open(text_file, 'w', encoding="utf-8") as file:
        file.write(f"checkpoint file: {checkpoint_file}\n")
        file.write(f"sampler_type: {args.sampler_type}\n")
        file.write(f"predictor: {args.predictor}\n")
        file.write(f"corrector: {args.corrector}\n")
        file.write(f"corrector_steps: {args.corrector_steps}\n")
        file.write(f"N: {args.N}\n")
        file.write(f"eps: {args.eps}\n")
        file.write(f"snr: {args.snr}\n")
        if args.sampler_type == "ode":
            file.write(f"atol: {args.atol}\n")
            file.write(f"rtol: {args.rtol}\n")
        if args.latent:
            file.write(f"Latent mode: {args.latent_mode}\n")
        file.write(f"Real number of diffusion steps: {nfe}\n")
        file.write(f"rtf: {rtf_mean:.3f} (+/- {rtf_std:.3f})\n")
