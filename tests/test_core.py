"""Focused tests for the standalone Gaussian flow generator."""

import tempfile
import unittest
from pathlib import Path

import torch

from pep_cfm.common import GaussianPrior, integrate
from pep_cfm.data import DataProcessor
from pep_cfm.model import FixedOrthogonalProjection


class GaussianFlowTests(unittest.TestCase):
    """Cover Gaussian sampling, model geometry, integration, and input parsing."""

    def test_gaussian_prior_shape_and_seed(self):
        prior = GaussianPrior()
        torch.manual_seed(17)
        first = prior.sample(4, torch.device("cpu"))
        torch.manual_seed(17)
        second = prior.sample(4, torch.device("cpu"))
        self.assertEqual(first.shape, (4, 32))
        self.assertTrue(torch.equal(first, second))

    def test_projection_is_seeded_and_isometric(self):
        first = FixedOrthogonalProjection(12)
        second = FixedOrthogonalProjection(12)
        self.assertTrue(torch.equal(first.weight, second.weight))
        self.assertFalse(first.weight.requires_grad)
        torch.testing.assert_close(first.weight.T @ first.weight, torch.eye(32), atol=1e-6, rtol=0)

    def test_midpoint_integrator(self):
        x = torch.ones(1, 180)
        h = torch.zeros(1, 31, dtype=torch.long)

        def velocity(state, time, condition):
            return state + time

        torch.testing.assert_close(integrate(velocity, x, h, "euler", 1), x * 2)
        torch.testing.assert_close(integrate(velocity, x, h, "midpoint", 1), x * 3)

    def test_data_reader_accepts_header_and_no_header(self):
        sequence = "ACDEFGHIK"
        with tempfile.TemporaryDirectory() as temp:
            pseudo = Path(temp) / "pseudo.txt"
            pseudo.write_text("HLA-A02:01 " + "A" * 34 + "\n")
            processor = DataProcessor.from_file(pseudo)
            for contents in (
                f"peptide label hla\n{sequence} 1 HLA-A02:01\n",
                f"{sequence} 1 HLA-A02:01\n",
            ):
                data = Path(temp) / "training.txt"
                data.write_text(contents)
                peptides, alleles = processor.read_training_data(data)
                self.assertEqual(peptides, [sequence])
                self.assertEqual(alleles, ["HLA-A02:01"])


if __name__ == "__main__":
    unittest.main()
