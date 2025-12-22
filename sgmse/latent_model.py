import time
from math import ceil
import warnings

import torch
import pytorch_lightning as pl
from torch_ema import ExponentialMovingAverage

from sgmse import sampling
from sgmse.backbones import BackboneRegistry
from sgmse.sdes import SDERegistry
from sgmse.backbones.ldm.refusion_unet import RefusionUNet
from sgmse.util.inference import evaluate_model_ldm


class LatentScoreModel(pl.LightningModule):
    @staticmethod
    def add_argparse_args(parser):
        parser.add_argument("--ae_embed_dim", type=int, default=8)
        parser.add_argument("--training_mode", choices=["ae", "diff", "ae_diff"], default="ae")
        parser.add_argument("--ae_loss_weight", type=float, default=0.5)
        parser.add_argument("--ae_ckpt", type=str, default="")
        parser.add_argument("--ae_latent_scaling_factor", type=float, default=1.0)
        return parser

    def __init__(
        self, backbone, sde, lr=1e-4, ema_decay=0.999, t_eps=3e-2,
        num_eval_files=20, loss_type='mse', sr=48000, data_module_cls=None,
        ae_embed_dim=8, training_mode="ae_diff", **kwargs
    ):
        """
        Create a new LatentScoreModel.

        Args:
            backbone: Backbone DNN that serves as a score-based model.
            sde: The SDE that defines the diffusion process.
            lr: The learning rate of the optimizer. (1e-4 by default).
            ema_decay: The decay constant of the parameter EMA (0.999 by default).
            t_eps: The minimum time to practically run for to avoid issues very close to zero (1e-5 by default).
            loss_type: The type of loss to use (wrt. noise z/std). Options are 'mse' (default), 'mae'
            ae_embed_dim: number of dimiensions in the quantized embedding space.
            training_mode: Whether to train only autoencoder or latent diffusion or both models.
            kwargs:
                ae_loss_weight: weight of the autoencoder loss when both models
                                (autoencoder and diffusion) are trained (0.5 by default).
                ae_ckpt: path to checkpoint from which only autoencoder should be loaded.
                ae_latent_scaling_factor: scaling factor for latent space (1.0 by default).
        """
        super().__init__()
        self.autoencoder = RefusionUNet(
                to_audio_func=self.to_audio,
                **kwargs,
        )
        self.latent_scaling_factor = kwargs["ae_latent_scaling_factor"]
        # Load autoencoder weights
        if "ae_ckpt" in kwargs and kwargs["ae_ckpt"]:
            self.autoencoder.load_model(kwargs["ae_ckpt"], self.device)
            kwargs["ae_ckpt"] = "" # FIXME dirty hack to not save autoencoder path in checkpoint (maybe move it to save_state function)

        # Initialize Backbone Latent Diffusion DNN
        dnn_cls = BackboneRegistry.get_by_name(backbone)
        self.diffusion = dnn_cls(
            num_channels=2 * ae_embed_dim,
            in_channels=2 * ae_embed_dim,
            out_ch=ae_embed_dim,
            image_size=kwargs["ae_resolution"],
            **kwargs,
        )

        # Initialize SDE
        sde_cls = SDERegistry.get_by_name(sde)
        self.sde = sde_cls(**kwargs)
        # Training mode
        self.training_mode = training_mode
        self.ae_loss_weight = kwargs["ae_loss_weight"]
        if self.training_mode == "ae":
            # Do not train diffusion model
            for p in self.diffusion.parameters():
                p.requires_grad = False
            self.ae_loss_weight = 1.0
        elif self.training_mode == "diff":
            # Do not train autoencoder model
            for p in self.autoencoder.parameters():
                p.requires_grad = False
            self.ae_loss_weight = 0.0
        # Store hyperparams and save them
        self.lr = lr
        self.ema_decay = ema_decay
        self.ema = ExponentialMovingAverage(self.parameters(), decay=self.ema_decay)
        self._error_loading_ema = False
        self.t_eps = t_eps
        self.loss_type = loss_type
        self.num_eval_files = num_eval_files
        self.sr = sr

        self.save_hyperparameters(ignore=['no_wandb'])
        self.data_module = data_module_cls(**kwargs, gpu=kwargs.get('gpus', 0) > 0)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def optimizer_step(self, *args, **kwargs):
        # Method overridden so that the EMA params are updated after each optimizer step
        super().optimizer_step(*args, **kwargs)
        self.ema.update(self.parameters())

    # on_load_checkpoint / on_save_checkpoint needed for EMA storing/loading
    def on_load_checkpoint(self, checkpoint):
        ema = checkpoint.get('ema', None)
        if ema is not None:
            self.ema.load_state_dict(checkpoint['ema'])
        else:
            self._error_loading_ema = True
            warnings.warn("EMA state_dict not found in checkpoint!")

    def on_save_checkpoint(self, checkpoint):
        checkpoint['ema'] = self.ema.state_dict()

    def train(self, mode, no_ema=False):
        res = super().train(mode)  # call the standard `train` method with the given mode
        if not self._error_loading_ema:
            if not mode and not no_ema:
                # eval
                self.ema.store(self.parameters())        # store current params in EMA
                self.ema.copy_to(self.parameters())      # copy EMA parameters over current params for evaluation
            else:
                # train
                if self.ema.collected_params is not None:
                    self.ema.restore(self.parameters())  # restore the EMA weights (if stored)
        return res

    def eval(self, no_ema=False):
        return self.train(False, no_ema=no_ema)

    def _loss(self, err):
        if self.loss_type == 'mse':
            losses = torch.square(err.abs())
        elif self.loss_type == 'mae':
            losses = err.abs()
        # taken from reduce_op function: sum over channels and position and mean over batch dim
        # presumably only important for absolute loss number, not for gradients
        loss = torch.mean(0.5*torch.sum(losses.reshape(losses.shape[0], -1), dim=-1))
        return loss

    def _encoder_step(self, x):
        z, h = self.autoencoder.encode(x)

        z = z * self.latent_scaling_factor
        return z, h

    def _step(self, batch, batch_idx):
        x, y = batch # x - clean, y - distorted
        loss_dict = {}
        z_x, _ = self._encoder_step(x)
        z_y, h_y = self._encoder_step(y)

        diff_loss = 0.0
        if self.training_mode in ["diff", "ae_diff"]:
            # latent diffusion
            t = torch.rand(z_x.shape[0], device=z_x.device) * (self.sde.T - self.t_eps) + self.t_eps
            mean, std = self.sde.marginal_prob(z_x, t, z_y)
            zt = torch.randn_like(z_x) # i.i.d. normal distributed with var=0.5
            sigmas = std[:, None, None, None]
            perturbated_data = mean + sigmas * zt
            score = self(perturbated_data, t, z_y)
            err = score * sigmas + zt
            diff_loss = self._loss(err)

        ae_loss = 0.0
        if self.training_mode in ["ae", "ae_diff"]:
            # if train only autoencoder, than latent space is z_x
            # if diffusion, than latent space is perturbated_data - score?
            if self.training_mode == "ae_diff":
                z_x = perturbated_data - score

            # autoencoder - decoder
            z_x = z_x / self.latent_scaling_factor
            z_y = z_y / self.latent_scaling_factor
            rec_lgt_hlq = self.autoencoder.decode(z_x, h_y) # latent GT, hidden LQ
            rec_llq_hlq = self.autoencoder.decode(z_y, h_y) # latent LQ, hidden LQ

            ae_loss, ae_loss_dict = self.autoencoder.get_loss(
                rec_lgt_hlq,
                x,
                rec_llq_hlq,
                y,
                z_y,
            )
            loss_dict.update(ae_loss_dict)

        loss = self.ae_loss_weight * ae_loss + (1 - self.ae_loss_weight) * diff_loss
        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        loss, loss_dict = self._step(batch, batch_idx)
        self.log('train_loss', loss, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(loss_dict, on_step=True, on_epoch=True, sync_dist=True)
        if torch.isnan(loss):
            warnings.warn(f"Warning: loss is NaN. Batch idx: {batch_idx}")
            return None
        return loss

    def validation_step(self, batch, batch_idx):
        loss, loss_dict = self._step(batch, batch_idx)
        self.log('valid_loss', loss, on_step=False, on_epoch=True, sync_dist=True)
        loss_dict = {f'valid_{k}': v for k, v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=False, on_epoch=True, sync_dist=True)

        # Evaluate speech enhancement performance
        if batch_idx == 0 and self.num_eval_files != 0:
            pesq, si_sdr, estoi, fig_latent_in, fig_latent_out, fig_latent_target, \
                    fig_latent_diff, fig_spec, fig_spec_reconstructed, \
                    clean_audio, distorted_audio, enhanced_audio, ae_reconstructed_audio, sr \
                    = evaluate_model_ldm(self, self.num_eval_files)
            self.log('pesq', pesq, on_step=False, on_epoch=True, sync_dist=True)
            self.log('si_sdr', si_sdr, on_step=False, on_epoch=True, sync_dist=True)
            self.log('estoi', estoi, on_step=False, on_epoch=True, sync_dist=True)
            self.logger.experiment.add_figure(
                    "eval/latent_visualization_in",
                    fig_latent_in,
                    global_step=self.current_epoch)
            self.logger.experiment.add_figure(
                    "eval/latent_visualization_out",
                    fig_latent_out,
                    global_step=self.current_epoch)
            self.logger.experiment.add_figure(
                    "eval/latent_visualization_target",
                    fig_latent_target,
                    global_step=self.current_epoch)
            self.logger.experiment.add_figure(
                    "eval/latent_visualization_diff(out-target)",
                    fig_latent_diff,
                    global_step=self.current_epoch)
            self.logger.experiment.add_figure(
                    "eval/spectrograms",
                    fig_spec,
                    global_step=self.current_epoch)
            self.logger.experiment.add_figure(
                    "eval/spectrograms_reconstructed",
                    fig_spec_reconstructed,
                    global_step=self.current_epoch)
            self.logger.experiment.add_audio(
                    "eval/audio/clean",
                    clean_audio,
                    global_step=self.current_epoch,
                    sample_rate=sr)
            self.logger.experiment.add_audio(
                    "eval/audio/distorted",
                    distorted_audio,
                    global_step=self.current_epoch,
                    sample_rate=sr)
            self.logger.experiment.add_audio(
                    "eval/audio/enhanced",
                    enhanced_audio,
                    global_step=self.current_epoch,
                    sample_rate=sr)
            self.logger.experiment.add_audio(
                    "eval/audio/ae_reconstruction",
                    ae_reconstructed_audio,
                    global_step=self.current_epoch,
                    sample_rate=sr)

        return loss

    def forward(self, x, t, y):
        # Run only latent diffusion model
        dnn_input = torch.cat([x, y], dim=1)
        score = -self.diffusion(dnn_input, t)

        return score

    def to(self, *args, **kwargs):
        """Override PyTorch .to() to also transfer the EMA of the model weights"""
        self.ema.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def get_pc_sampler(self, predictor_name, corrector_name, y,
                       N=None, minibatch=None, **kwargs):
        N = self.sde.N if N is None else N
        sde = self.sde.copy()
        sde.N = N

        kwargs = {"eps": self.t_eps, **kwargs}
        if minibatch is None:
            return sampling.get_pc_sampler(
                    predictor_name, corrector_name, sde=sde, score_fn=self,
                    y=y, **kwargs)
        else:
            M = y.shape[0]
            def batched_sampling_fn():
                samples, ns = [], []
                for i in range(int(ceil(M / minibatch))):
                    y_mini = y[i*minibatch:(i+1)*minibatch]
                    sampler = sampling.get_pc_sampler(
                            predictor_name, corrector_name, sde=sde, score_fn=self,
                            y=y_mini, **kwargs)
                    sample, n = sampler()
                    samples.append(sample)
                    ns.append(n)
                samples = torch.cat(samples, dim=0)
                return samples, ns
            return batched_sampling_fn

    def get_ode_sampler(self, y, N=None, minibatch=None, **kwargs):
        N = self.sde.N if N is None else N
        sde = self.sde.copy()
        sde.N = N

        kwargs = {"eps": self.t_eps, **kwargs}
        if minibatch is None:
            return sampling.get_ode_sampler(sde, self, y=y, **kwargs)
        else:
            M = y.shape[0]
            def batched_sampling_fn():
                samples, ns = [], []
                for i in range(int(ceil(M / minibatch))):
                    y_mini = y[i*minibatch:(i+1)*minibatch]
                    sampler = sampling.get_ode_sampler(sde, self, y=y_mini, **kwargs)
                    sample, n = sampler()
                    samples.append(sample)
                    ns.append(n)
                samples = torch.cat(samples, dim=0)
                return sample, ns
            return batched_sampling_fn

    def train_dataloader(self):
        return self.data_module.train_dataloader()

    def val_dataloader(self):
        return self.data_module.val_dataloader()

    def test_dataloader(self):
        return self.data_module.test_dataloader()

    def setup(self, stage=None):
        return self.data_module.setup(stage=stage)

    def to_audio(self, spec, length=None):
        return self._istft(self._backward_transform(spec), length)

    def _forward_transform(self, spec):
        return self.data_module.spec_fwd(spec)

    def _backward_transform(self, spec):
        return self.data_module.spec_back(spec)

    def _stft(self, sig):
        return self.data_module.stft(sig)

    def _istft(self, spec, length=None):
        return self.data_module.istft(spec, length)

    def enhance(self, y, sampler_type="pc", predictor="reverse_diffusion",
        corrector="ald", N=30, corrector_steps=1, snr=0.5, timeit=False,
        mode="ae_diff", **kwargs
    ):
        """
        One-call speech enhancement of noisy speech `y`, for convenience.
        """
        start = time.time()
        T_orig = y.size(1)

        # Normalize
        norm_factor = y.abs().max().item()
        y = y / norm_factor

        # Prepare DNN input
        Y = torch.unsqueeze(self._forward_transform(self._stft(y.to(self.device))), 0)

        # Autoencoder - encoder
        # why when added autoencoder gradient is enabled?
        # maybe because it is not in forward, so eval() doesn't work?
        with torch.no_grad(): # why when added autoencoder gradient is enabled?
            z, h_y = self._encoder_step(Y.to(self.device))

            if mode == "ae_diff":
                # Get reverse sampling
                if sampler_type == "pc":
                    sampler = self.get_pc_sampler(predictor, corrector, z, N=N,
                        corrector_steps=corrector_steps, snr=snr, intermediate=False,
                        **kwargs)
                elif sampler_type == "ode":
                    sampler = self.get_ode_sampler(z, N=N, **kwargs)
                else:
                    print(f"{sampler_type} is not a valid sampler type!")
                sample, nfe = sampler()
            elif mode == "ae":
                sample = z
                nfe = 0
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            # Autoencoder - decoder
            sample = sample / self.latent_scaling_factor
            reconstruction = self.autoencoder.decode(sample, h_y)

            # Backward transform in time domain
            x_hat = self.to_audio(reconstruction.squeeze(), T_orig)

        # Renormalize
        x_hat = x_hat * norm_factor

        x_hat = x_hat.squeeze().cpu().numpy()
        end = time.time()
        if timeit:
            rtf = (end-start)/(len(x_hat)/self.sr)
            return x_hat, nfe, rtf
        else:
            return x_hat
