"""Generate peptides from a trained Gaussian-prior flow model."""

import logging
import os
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from pep_cfm.common import (
    GaussianPrior,
    SamplingConfig,
    integrate,
    resolve_device,
    validate_sampling_config,
)
from pep_cfm.data import DataProcessor
from pep_cfm.evaluation import evaluate_netmhcpan, write_entropy
from pep_cfm.model import NUM_CLASSES, PEPTIDE_LEN, ConditionalFlowGenerator


def _resolve_config(args: DictConfig, saved: dict) -> SamplingConfig:
    values = dict(saved["sampling"])
    for key in (
        "seed",
        "proj_seed",
        "pseudo_file",
        "jitter_std",
        "ode_solver",
        "ode_steps",
        "inference_seed",
    ):
        value = getattr(args, key)
        if value is not None:
            if key == "proj_seed" and value != values[key]:
                raise ValueError("proj_seed must match the checkpoint")
            values[key] = str(Path(value).resolve()) if key == "pseudo_file" else value
    config = SamplingConfig(**values)
    validate_sampling_config(config)
    return config


def _generate(
    model: ConditionalFlowGenerator,
    processor: DataProcessor,
    alleles: list[str],
    config: SamplingConfig,
    batch_size: int,
    samples_per_hla: int,
    device: torch.device,
    output: Path,
) -> None:
    model.eval()
    torch.manual_seed(config.inference_seed if config.inference_seed is not None else config.seed)
    prior = GaussianPrior()
    with output.open("x") as file:
        for allele in alleles:
            h = processor.encode_hla(allele).unsqueeze(0).to(device)
            for start in range(0, samples_per_hla, batch_size):
                count = min(batch_size, samples_per_hla - start)
                x_0 = model.source(prior.sample(count, device), config.jitter_std)
                x = integrate(
                    model.v_net,
                    x_0,
                    h.expand(count, -1),
                    config.ode_solver,
                    config.ode_steps,
                )
                tokens = x.reshape(count, PEPTIDE_LEN, NUM_CLASSES).argmax(dim=-1).cpu() + 2
                file.writelines(f"{processor.decode_peptide(row)}\t{allele}\n" for row in tokens)


@hydra.main(version_base=None, config_path="conf", config_name="infer")
def main(args: DictConfig) -> None:
    """Load a checkpoint, generate peptide-HLA pairs, and optionally score them."""
    for key in ("batch_size", "samples_per_hla"):
        value = args[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if args.checkpoint is None or not Path(args.checkpoint).is_file():
        raise ValueError("checkpoint must point to an existing model checkpoint")
    checkpoint = Path(args.checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = _resolve_config(args, saved)
    processor = DataProcessor.from_file(config.pseudo_file)
    if args.hla_file is None:
        alleles = list(processor.pseudo_mapping)
    else:
        alleles = [line.strip() for line in Path(args.hla_file).read_text().splitlines() if line.strip()]
    if not alleles or len(alleles) != len(set(alleles)):
        raise ValueError("HLA list must contain at least one allele and no duplicates")
    for allele in alleles:
        if allele not in processor.pseudo_mapping:
            raise ValueError(f"HLA allele not found in pseudo-sequence file: {allele}")
    if args.netmhcpan is not None and not (
        Path(args.netmhcpan).is_file() and os.access(args.netmhcpan, os.X_OK)
    ):
        raise ValueError(f"netmhcpan is not an executable file: {args.netmhcpan}")

    device = resolve_device()
    torch.manual_seed(config.seed)
    model = ConditionalFlowGenerator(
        **saved["model_config"],
        proj_seed=config.proj_seed,
    ).to(device)
    model.load_state_dict(saved["model"])
    if saved["ema_velocity"] is not None:
        model.v_net.load_state_dict(saved["ema_velocity"])

    run_dir = Path(HydraConfig.get().runtime.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Generating on %s with configuration %s", device, config)
    generated = run_dir / "generated_peptides.txt"
    _generate(
        model,
        processor,
        alleles,
        config,
        args.batch_size,
        args.samples_per_hla,
        device,
        generated,
    )
    write_entropy(generated)
    if args.netmhcpan is not None:
        evaluate_netmhcpan(
            generated,
            run_dir / "netmhc_evaluation",
            Path(args.netmhcpan).resolve(),
            alleles,
            args.samples_per_hla,
            checkpoint.name,
        )


if __name__ == "__main__":
    main()
