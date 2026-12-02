"""Train the Gaussian-prior conditional flow generator."""

import logging
from dataclasses import asdict
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from pep_cfm.common import (
    GaussianPrior,
    SamplingConfig,
    resolve_device,
    validate_sampling_config,
)
from pep_cfm.data import DataProcessor, PeptideDataset
from pep_cfm.model import NUM_CLASSES, ConditionalFlowGenerator


def flow_loss(
    model: ConditionalFlowGenerator,
    z_std: Tensor,
    tokens: Tensor,
    h: Tensor,
    jitter_std: float,
) -> Tensor:
    """Fit the constant target velocity along independent source-target pairs."""
    x_0 = model.source(z_std, jitter_std)
    x_1 = F.one_hot(tokens - 2, NUM_CLASSES).flatten(1).to(x_0)
    t = torch.rand((len(x_0), 1), device=x_0.device, dtype=x_0.dtype)
    x_t = (1 - t) * x_0 + t * x_1
    return F.mse_loss(model.v_net(x_t, t, h), x_1 - x_0)


def _train(
    model: ConditionalFlowGenerator,
    dataset: PeptideDataset,
    config: SamplingConfig,
    epochs: int,
    batch_size: int,
    ema_enabled: bool,
    device: torch.device,
    checkpoint: Path,
    writer: SummaryWriter,
) -> None:
    batches = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    prior = GaussianPrior()
    optimizer = torch.optim.AdamW(model.v_net.parameters(), lr=1e-4)
    ema = AveragedModel(model.v_net, multi_avg_fn=get_ema_multi_avg_fn(0.999)) if ema_enabled else None
    step = 0

    for epoch in range(1, epochs + 1):
        for tokens, h in batches:
            tokens, h = tokens.to(device), h.to(device)
            z_std = prior.sample(len(tokens), device)
            optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(model, z_std, tokens, h, config.jitter_std)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model.v_net)
            step += 1
            writer.add_scalar("loss/train", loss.detach().item(), step)

        writer.add_scalar("epoch", epoch, step)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "ema_velocity": ema.module.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "model_config": {
                    "hla_len": dataset.processor.hla_len,
                    "hla_alphabet_size": len(dataset.processor.alphabet) + 2,
                },
                "sampling": asdict(config),
                "epoch": epoch,
                "step": step,
            },
            temporary,
        )
        temporary.replace(checkpoint)
        logging.info("Epoch %d/%d complete; checkpoint saved to %s", epoch, epochs, checkpoint)


@hydra.main(version_base=None, config_path="conf", config_name="train")
def main(args: DictConfig) -> None:
    """Validate inputs and train the Gaussian-prior generator."""
    for key in ("epochs", "batch_size"):
        value = args[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(args.ema, bool):
        raise ValueError("ema must be a boolean")
    for key in ("train_data", "pseudo_file"):
        if args[key] is None or not Path(args[key]).is_file():
            raise ValueError(f"{key} must point to an existing file")

    config = SamplingConfig(
        seed=args.seed,
        proj_seed=args.proj_seed,
        pseudo_file=str(Path(args.pseudo_file).resolve()),
        jitter_std=args.jitter_std,
        ode_solver=args.ode_solver,
        ode_steps=args.ode_steps,
        inference_seed=args.inference_seed,
    )
    validate_sampling_config(config)
    processor = DataProcessor.from_file(config.pseudo_file)
    peptides, alleles = processor.read_training_data(args.train_data)
    dataset = PeptideDataset(peptides, alleles, processor)

    torch.manual_seed(config.seed)
    device = resolve_device()
    model = ConditionalFlowGenerator(
        processor.hla_len,
        len(processor.alphabet) + 2,
        proj_seed=config.proj_seed,
    ).to(device)
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Training on %s using %d canonical peptide-HLA pairs", device, len(dataset))
    with SummaryWriter(run_dir / "tensorboard") as writer:
        _train(
            model,
            dataset,
            config,
            args.epochs,
            args.batch_size,
            args.ema,
            device,
            run_dir / "latest.pt",
            writer,
        )


if __name__ == "__main__":
    main()
