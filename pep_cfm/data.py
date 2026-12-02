"""Local peptide and HLA tokenization and training-data loading."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from pep_cfm.model import AMINO_ACIDS, PEPTIDE_LEN


class DataProcessor:
    """Read peptide rows and encode peptides and HLA pseudo-sequences."""

    def __init__(self, pseudo_mapping: dict[str, str]):
        if not pseudo_mapping:
            raise ValueError("Pseudo-sequence file contains no HLA alleles")
        self.pseudo_mapping = pseudo_mapping
        self.alphabet = AMINO_ACIDS
        self.char_to_idx = {char: index + 2 for index, char in enumerate(self.alphabet)}
        self.idx_to_char = {index + 2: char for index, char in enumerate(self.alphabet)}
        self.hla_len = max(map(len, pseudo_mapping.values()))

    @classmethod
    def from_file(cls, path: str | Path) -> DataProcessor:
        """Load whitespace-delimited HLA allele and pseudo-sequence pairs."""
        pseudo_mapping: dict[str, str] = {}
        with Path(path).open() as file:
            for line_number, line in enumerate(file, 1):
                fields = line.split()
                if not fields or fields[0].startswith("#"):
                    continue
                if len(fields) < 2:
                    raise ValueError(f"{path}:{line_number}: expected an allele and pseudo-sequence")
                pseudo_mapping[fields[0]] = fields[1]
        return cls(pseudo_mapping)

    def encode_peptide(self, sequence: str) -> Tensor:
        if len(sequence) != PEPTIDE_LEN or not set(sequence) <= set(self.alphabet):
            raise ValueError(f"Expected a canonical {PEPTIDE_LEN}-mer, got {sequence!r}")
        return torch.tensor([self.char_to_idx[char] for char in sequence], dtype=torch.long)

    def decode_peptide(self, tokens: Tensor) -> str:
        return "".join(self.idx_to_char[int(token)] for token in tokens)

    def encode_hla(self, allele: str) -> Tensor:
        try:
            sequence = self.pseudo_mapping[allele]
        except KeyError as error:
            raise ValueError(f"HLA allele not found in pseudo-sequence file: {allele}") from error
        encoded = [self.char_to_idx.get(char, 1) for char in sequence]
        encoded.extend([0] * (self.hla_len - len(encoded)))
        return torch.tensor(encoded, dtype=torch.long)

    def read_training_data(self, path: str | Path) -> tuple[list[str], list[str]]:
        """Read peptide, label, and HLA columns, accepting files with or without a header."""
        peptides: list[str] = []
        alleles: list[str] = []
        with Path(path).open() as file:
            for line_number, line in enumerate(file, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) < 3:
                    raise ValueError(f"{path}:{line_number}: expected peptide, label, and HLA columns")
                peptide, label, allele = fields[:3]
                try:
                    int(label)
                except ValueError:
                    if not peptides and label.lower() in {"label", "target", "y"}:
                        continue
                    raise ValueError(f"{path}:{line_number}: label must be an integer")
                if len(peptide) != PEPTIDE_LEN or not set(peptide) <= set(self.alphabet):
                    continue
                if allele not in self.pseudo_mapping:
                    raise ValueError(f"{path}:{line_number}: unknown HLA allele {allele!r}")
                peptides.append(peptide)
                alleles.append(allele)
        if not peptides:
            raise ValueError(f"No canonical {PEPTIDE_LEN}-mers found in {path}")
        return peptides, alleles


class PeptideDataset(Dataset[tuple[Tensor, Tensor]]):
    """Encode peptide-HLA pairs for conditional flow training."""

    def __init__(
        self,
        peptides: list[str],
        alleles: list[str],
        processor: DataProcessor,
    ):
        if len(peptides) != len(alleles):
            raise ValueError("Peptide and HLA lists must have equal lengths")
        self.peptides = peptides
        self.alleles = alleles
        self.processor = processor

    def __len__(self) -> int:
        """Return the number of peptide-HLA pairs."""
        return len(self.peptides)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Encode one peptide-HLA pair."""
        return (
            self.processor.encode_peptide(self.peptides[index]),
            self.processor.encode_hla(self.alleles[index]),
        )
