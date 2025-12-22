import argparse
from argparse import ArgumentParser

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger, CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

import wandb

from sgmse.backbones.shared import BackboneRegistry
from sgmse.data_module import SpecsDataModule
from sgmse.sdes import SDERegistry
from sgmse.model import ScoreModel
from sgmse.latent_model import LatentScoreModel
from sgmse.backbones.ldm.refusion_utils import AERegistry


def get_argparse_groups(parser):
     groups = {}
     for group in parser._action_groups:
          group_dict = { a.dest: getattr(args, a.dest, None) for a in group._group_actions }
          groups[group.title] = argparse.Namespace(**group_dict)
     return groups


if __name__ == '__main__':
     # throwaway parser for dynamic args - see https://stackoverflow.com/a/25320537/3090225
     base_parser = ArgumentParser(add_help=False)
     parser = ArgumentParser()
     for parser_ in (base_parser, parser):
          parser_.add_argument("--backbone", type=str, choices=BackboneRegistry.get_all_names(), default="ncsnpp")
          parser_.add_argument("--sde", type=str, choices=SDERegistry.get_all_names(), default="ouve")
          parser_.add_argument("--ae_class", type=str, choices=AERegistry.get_all_names(), default="RAE")
          parser_.add_argument("--latent", action='store_true',
                               help="Use latent score model.")
          parser_.add_argument("--nolog", action='store_true',
                               help="Turn off wandb logging. Store logs in text file.")
          parser_.add_argument("--tblog", action='store_true',
                               help="Turn off wandb logging. Store logs in tensorboard file.")
          parser_.add_argument("--wandb_name", type=str, default=None, help="Name for wandb logger. If not set, a random name is generated.")
          parser_.add_argument("--ckpt", type=str, default=None, help="Resume training from checkpoint.")
          parser_.add_argument("--root_dir", type=str, default="", help="Root directory for storing logs.")
          parser_.add_argument("--save_top_k_last",
                               type=int,
                               default=2,
                               help="Number of top k last checkpoints to store")
          parser_.add_argument("--save_top_k_valid",
                               type=int,
                               default=0,
                               help="Number of top k best valid loss checkpoints to store")
          parser_.add_argument("--save_top_k_estoi",
                               type=int,
                               default=0,
                               help="Number of top k best estoi checkpoints to store")
          parser_.add_argument("--sr",
                               type=int,
                               default=48000,
                               help="The sample rate of the audio files.")

     temp_args, _ = base_parser.parse_known_args()

     # Add specific args for ScoreModel, pl.Trainer, the SDE class and backbone DNN class
     backbone_cls = BackboneRegistry.get_by_name(temp_args.backbone)
     ae_cls = AERegistry.get_by_name(temp_args.ae_class)
     sde_class = SDERegistry.get_by_name(temp_args.sde)
     trainer_parser = parser.add_argument_group("Trainer", description="Lightning Trainer")
     trainer_parser.add_argument("--accelerator", type=str, default="gpu", help="Supports passing different accelerator types.")
     trainer_parser.add_argument("--devices", default="auto", help="How many gpus to use.")
     trainer_parser.add_argument("--accumulate_grad_batches", type=int, default=1, help="Accumulate gradients.")
     trainer_parser.add_argument("--max_epochs",
                                 type=int,
                                 default=1000,
                                 help="Number of training epochs.")
     trainer_parser.add_argument("--gradient_clip_val",
                                 type=float,
                                 default=0,
                                 help="Gradient clipping value (by default not used).")

     ScoreModel.add_argparse_args(
          parser.add_argument_group("ScoreModel", description=ScoreModel.__name__))
     LatentScoreModel.add_argparse_args(
          parser.add_argument_group("LatentScoreModel", description=LatentScoreModel.__name__))
     sde_class.add_argparse_args(
          parser.add_argument_group("SDE", description=sde_class.__name__))
     backbone_cls.add_argparse_args(
          parser.add_argument_group("Backbone", description=backbone_cls.__name__))
     ae_cls.add_argparse_args(
          parser.add_argument_group("Autoencoder", description=ae_cls.__name__))
     # Add data module args
     data_module_cls = SpecsDataModule
     data_module_cls.add_argparse_args(
          parser.add_argument_group("DataModule", description=data_module_cls.__name__))
     # Parse args and separate into groups
     args = parser.parse_args()
     arg_groups = get_argparse_groups(parser)

     # Initialize logger, trainer, model, datamodule
     if args.latent:
         model = LatentScoreModel(
              backbone=args.backbone, sde=args.sde,
              data_module_cls=data_module_cls,
              **{
                  **vars(arg_groups['ScoreModel']),
                  **vars(arg_groups['LatentScoreModel']),
                  **vars(arg_groups['SDE']),
                  **vars(arg_groups['Backbone']),
                  **vars(arg_groups['DataModule']),
                  **vars(arg_groups['Autoencoder'])
              }
         )
     else:
         model = ScoreModel(
              backbone=args.backbone, sde=args.sde, data_module_cls=data_module_cls,
              **{
                   **vars(arg_groups['ScoreModel']),
                   **vars(arg_groups['SDE']),
                   **vars(arg_groups['Backbone']),
                   **vars(arg_groups['DataModule'])
              }
         )

     # Set up logger configuration
     if args.nolog or args.tblog:
          logger = CSVLogger(args.root_dir) if args.nolog else TensorBoardLogger(args.root_dir)
     else:
          logger = WandbLogger(project="sgmse", log_model=True, save_dir="logs", name=args.wandb_name)
          logger.experiment.log_code(args.root_dir)

     # Set up callbacks for logger
     if type(logger) is WandbLogger:
          callbacks = [ModelCheckpoint(dirpath=f"logs/{logger.version}", save_last=True, filename='{epoch}-last')]
          if args.num_eval_files:
               checkpoint_callback_estoi = ModelCheckpoint(dirpath=f"logs/{logger.version}",
                    save_top_k=2, monitor="estoi", mode="max", filename='{epoch}-{estoi:.2f}')
               checkpoint_callback_si_sdr = ModelCheckpoint(dirpath=f"logs/{logger.version}",
                    save_top_k=2, monitor="si_sdr", mode="max", filename='{epoch}-{si_sdr:.2f}')
               callbacks += [checkpoint_callback_estoi, checkpoint_callback_si_sdr]
     else:
          lr_monitor = LearningRateMonitor(logging_interval='step')
          # save k-last checkpoints
          checkpoint_callback_last = ModelCheckpoint(
                  save_top_k=args.save_top_k_last, monitor="epoch", mode="max",
                  filename="{epoch:04d}-{step}")
          # save k-last best checkpoints
          checkpoint_callback_valid = ModelCheckpoint(
                  save_top_k=args.save_top_k_valid, monitor="valid_loss",
                  mode="min", filename='{epoch:04d}-{step}-{valid_loss:.4f}')
          callbacks = [lr_monitor,
                       checkpoint_callback_last,
                       checkpoint_callback_valid]
          if args.num_eval_files:
              checkpoint_callback_estoi = ModelCheckpoint(
                      save_top_k=args.save_top_k_estoi, monitor="estoi",
                      mode="max", filename='{epoch:04d}-{step}-{estoi:.4f}')
              callbacks += [checkpoint_callback_estoi]

     # Initialize the Trainer and the DataModule
     trainer = pl.Trainer(
          **vars(arg_groups['Trainer']),
          strategy="ddp", logger=logger,
          log_every_n_steps=10, num_sanity_val_steps=1,
          callbacks=callbacks,
     )

     print("Experiment saved to:", trainer.logger.log_dir)

     # Train model
     trainer.fit(model, ckpt_path=args.ckpt)
