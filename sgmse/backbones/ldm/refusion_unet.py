# code directly adapted from Official PyTorch Implementations of Refusion (see below):
# https://github.com/Algolzw/image-restoration-sde/blob/main/codes/config/latent-dehazing/models/modules/UNet_arch.py
# changes were made only to facilitate interaction with latent model framework (`get_loss` method)
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sgmse.backbones.ldm.mrstft import get_mrstft_loss
from sgmse.backbones.ldm.refusion_utils import (
    AERegistry,
    default_conv,
    Downsample,
    Identity,
    LinearAttention,
    NonLinearity,
    PreNorm,
    ResBlock,
    Residual,
    Upsample,
)


@AERegistry.register("RAE")
class RefusionUNet(nn.Module):
    @staticmethod
    def add_argparse_args(parser):
        parser.add_argument("--ae_z_channels", type=int, default=8)
        parser.add_argument("--ae_in_channels", type=int, default=2)
        parser.add_argument("--ae_out_ch", type=int, default=2)
        parser.add_argument("--ae_ch", type=int, default=128)
        parser.add_argument("--ae_ch_mult", type=int, nargs="+", default=[1, 2, 4])
        parser.add_argument("--ae_mrstft_weight", type=float, default=1.0)
        parser.add_argument("--ae_l1_weight", type=float, default=0.0)
        parser.add_argument("--ae_regloss_weight", type=float, default=0.001)
        parser.add_argument("--ae_resolution", type=int, default=64)
        parser.add_argument("--ae_nohidden", action="store_true", help="Do not add hidden connections in RAE.")
        return parser

    def __init__(self, to_audio_func, ae_nohidden=False, **kwargs):
        super().__init__()

        in_ch=kwargs["ae_in_channels"]
        out_ch=kwargs["ae_out_ch"]
        ch=kwargs["ae_ch"]
        ch_mult=kwargs["ae_ch_mult"]
        embed_dim=kwargs["ae_z_channels"]

        self.nohidden = ae_nohidden

        self.depth = len(ch_mult)

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv = default_conv(in_ch, ch, 3)

        # layers
        self.encoder = nn.ModuleList([])
        self.decoder = nn.ModuleList([])
        ch_mult = [1] + ch_mult
        for i in range(self.depth):
            dim_in = ch * ch_mult[i]
            dim_out = ch * ch_mult[i+1]
            self.encoder.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in),
                block_class(dim_in=dim_in, dim_out=dim_in),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))) if i == (self.depth-1) else Identity(),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

            decoder_dim_in = dim_out + dim_in if not self.nohidden else dim_out
            self.decoder.insert(0, nn.ModuleList([
                block_class(dim_in=decoder_dim_in, dim_out=dim_out),
                block_class(dim_in=decoder_dim_in, dim_out=dim_out),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))) if i == (self.depth-1) else Identity(),
                Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            ]))

        mid_dim = ch * ch_mult[-1]
        self.latent_conv = default_conv(mid_dim, embed_dim, 1)
        self.post_latent_conv = default_conv(embed_dim, mid_dim, 1)
        self.final_conv = nn.Conv2d(ch, out_ch, 3, 1, 1)

        # mods
        self.to_audio_func = to_audio_func
        self.mrstft = get_mrstft_loss(kwargs["n_fft"], kwargs["hop_length"])

        self.mrstft_weight = kwargs["ae_mrstft_weight"]
        self.regloss_weight = kwargs["ae_regloss_weight"]
        self.l1_weight = kwargs["ae_l1_weight"] if "ae_l1_weight" in kwargs else 0.0
        if self.l1_weight:
            self.l1 = nn.L1Loss()

    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def encode(self, x):
        x = torch.cat((x[:,[0],:,:].real, x[:,[0],:,:].imag), dim=1)

        self.H, self.W = x.shape[2:]
        x = self.check_image_size(x, self.H, self.W)

        x = self.init_conv(x)
        h = [x] if not self.nohidden else None
        for b1, b2, attn, downsample in self.encoder:
            x = b1(x)
            if not self.nohidden:
                h.append(x)

            x = b2(x)
            x = attn(x)
            if not self.nohidden:
                h.append(x)

            x = downsample(x)

        x = self.latent_conv(x)
        return x, h

    def decode(self, x, h):
        x = self.post_latent_conv(x)
        for i, (b1, b2, attn, upsample) in enumerate(self.decoder):
            if not self.nohidden:
                x = torch.cat([x, h[-(i*2+1)]], dim=1)
            x = b1(x)

            if not self.nohidden:
                x = torch.cat([x, h[-(i*2+2)]], dim=1)
            x = b2(x)
            x = attn(x)

            x = upsample(x)

        x = self.final_conv(x + h[0]) if not self.nohidden else self.final_conv(x)
        x = x[..., :self.H, :self.W]

        x = torch.permute(x, (0, 2, 3, 1)).contiguous()
        x = torch.view_as_complex(x)[:, None, :, :]
        return x

    def forward(self, x):
        x, h = self.encode(x)
        x = self.decode(x, h)
        return x

    def get_loss(self, pred_x, target_x, pred_y, target_y, z_y):
        def get_mrsft_loss(pred, target):
            pred_audio = self.to_audio_func(pred.squeeze(dim=[1])).unsqueeze(dim=1)
            target_audio = self.to_audio_func(target.squeeze(dim=[1])).unsqueeze(dim=1)
            return self.mrstft(pred_audio, target_audio)

        mrstft_loss_x = get_mrsft_loss(pred_x, target_x)
        mrstft_loss_y = get_mrsft_loss(pred_y, target_y)
        mrstft_loss = mrstft_loss_x + mrstft_loss_y

        reg_loss = (z_y.mean()-target_y.mean()).abs() + (z_y.std() - target_y.std()*0.5).abs()

        total_loss = self.mrstft_weight * mrstft_loss + self.regloss_weight * reg_loss

        loss_dict = {
                "ae_mrstft/mrstft_x": mrstft_loss_x,
                "ae_mrstft/mrstft_y": mrstft_loss_y,
                "ae_mrstft/mrstft": mrstft_loss,
                "ae_reg_loss/reg_loss": reg_loss,
                "ae_total_loss/total_loss": total_loss,
        }

        if self.l1_weight:
            l1_loss_x = self.l1(pred_x, target_x)
            l1_loss_y = self.l1(pred_y, target_y)
            total_loss += self.l1_weight * (l1_loss_x + l1_loss_y)
            loss_dict["ae_l1_loss/l1_loss_x"] = l1_loss_x
            loss_dict["ae_l1_loss/l1_loss_y"] = l1_loss_y

        return total_loss, loss_dict


    def load_model(self, ckpt, device, strict=False):
        """Load only matching autoencoder weights from LDM checkpoint."""
        ckpt = torch.load(ckpt, map_location=device)["state_dict"]
        ae_ckpt = {}
        for key in ckpt:
            if key.startswith("autoencoder"):
                ae_key = key.replace("autoencoder.", "")
                ae_ckpt[ae_key] = ckpt[key]
        status = self.load_state_dict(ae_ckpt, strict=strict)
        print("Loaded autoencoder model:", status)
