import math

import torch
from torch import nn

from sgmse.backbones.ldm.modules import ResnetBlock, Downsample, Upsample, normalize, make_attn
from sgmse.backbones.shared import BackboneRegistry


class TimeEmbedding(nn.Module):
    def __init__(self, n_channels: int, temb_ch: int):
        super().__init__()
        self.n_channels = n_channels
        self.temb_ch = temb_ch
        self.linear1 = nn.Linear(self.n_channels, self.temb_ch)
        self.nonlinearity = nn.SiLU()
        self.linear2 = nn.Linear(self.temb_ch, self.temb_ch)

    def forward(self, t: torch.Tensor):
        half_dim = self.n_channels // 2
        emb = math.log(10_000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) *- emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.n_channels % 2 == 1: # zero pad
            emb = nn.functional.pad(emb, (0, 1, 0, 0))

        emb = self.linear1(emb)
        emb = self.nonlinearity(emb)
        emb = self.linear2(emb)
        return emb


@BackboneRegistry.register("latent_unet")
class UNet(nn.Module):

    @staticmethod
    def add_argparse_args(parser):
        parser.add_argument("--attn_resolutions", type=int, nargs='+', default=[])
        parser.add_argument("--num_res_blocks", type=int, default=2)
        parser.add_argument("--ch_mult", type=int, nargs='+', default=[])
        parser.add_argument("--ch", type=int, default=128)
        parser.add_argument("--resolution", type=int, default=256)
        parser.add_argument("--normalize_groups", type=int, default=32)
        return parser

    def __init__(self, *, ch, out_ch, ch_mult=(1, 2, 4, 8), num_res_blocks,
                 attn_resolutions, dropout=0.0, resample_with_conv=True,
                 in_channels, resolution, use_timestep=True,
                 use_linear_attn=False, attn_type="vanilla",
                 normalize_groups=32, **ignore_kwargs):
        super().__init__()
        if use_linear_attn:
            attn_type = "linear"
        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        self.use_timestep = use_timestep
        if self.use_timestep:
            # timestep embedding
            self.temb = TimeEmbedding(self.ch, self.temb_ch)

        # downsampling
        self.conv_in = nn.Conv2d(in_channels,
                                 self.ch,
                                 kernel_size=3,
                                 stride=1,
                                 padding=1)
        
        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                        ResnetBlock(in_channels=block_in,
                                    out_channels=block_out,
                                    temb_channels=self.temb_ch,
                                    dropout=dropout,
                                    normalize_groups=normalize_groups))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(make_attn(block_in,
                                          attn_type=attn_type,
                                          normalize_groups=normalize_groups))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resample_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,
                                       normalize_groups=normalize_groups)
        self.mid.attn_1 = make_attn(block_in,
                                    attn_type=attn_type,
                                    normalize_groups=normalize_groups)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout,
                                       normalize_groups=normalize_groups)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(ResnetBlock(in_channels=block_in + skip_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout,
                                         normalize_groups=normalize_groups))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(make_attn(block_in,
                                          attn_type=attn_type,
                                          normalize_groups=normalize_groups))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resample_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up) # prepend to get consistent order

        # end
        self.norm_out = normalize(block_in, num_groups=normalize_groups)
        self.nonlinearity = nn.SiLU() # swish activation
        self.conv_out = nn.Conv2d(block_in,
                                  out_ch,
                                  kernel_size=3,
                                  stride=1,
                                  padding=1)

    def forward(self, x, t=None):
        # timestep embedding
        if self.use_timestep:
            assert t is not None
            temb = self.temb(t)
        else:
            temb = None

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if self.down[i_level].attn:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](
                        torch.cat([h, hs.pop()], dim=1), temb)
                if self.up[i_level].attn:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # end
        h = self.norm_out(h)
        h = self.nonlinearity(h)
        h = self.conv_out(h)
        return h
