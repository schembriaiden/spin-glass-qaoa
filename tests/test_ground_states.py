"""Checks for the post-processing of the archived energy distributions."""

import unittest

import numpy as np

from spin_glass_qaoa.ground_states import ground_bitstrings, normalised_residual, state_metrics
from spin_glass_qaoa.ising import IsingModel, indices_to_spins


class GroundStateTests(unittest.TestCase):
    def test_endpoints_and_midpoint_for_asymmetric_spectrum(self):
        for energy, score in [(-7, 0), (1, 0.5), (9, 1)]:
            self.assertEqual(normalised_residual(energy, -7, 9), score)

    def test_invalid_ranges_and_energies(self):
        for args in [(0, 0, 0), (1, 2, 0), (8, -5, 6), (np.nan, -5, 6)]:
            with self.assertRaises(ValueError):
                normalised_residual(*args)

    def test_spin_reversal_and_additional_degeneracy(self):
        pair = IsingModel(2, ((0, 1, -1),))
        energies = pair.energies(indices_to_spins(np.arange(4), 2))
        self.assertEqual(ground_bitstrings(energies, 2), ["01", "10"])
        triangle = IsingModel(3, ((0, 1, -1), (1, 2, -1), (0, 2, -1)))
        energies = triangle.energies(indices_to_spins(np.arange(8), 3))
        self.assertEqual(len(ground_bitstrings(energies, 3)), 6)

    def test_ground_subspace_mass_and_energy_score(self):
        levels = np.array([-3.0, -3.0 + 1e-12, 1.0, 5.0])
        masses = np.array([0.2, 0.3, 0.25, 0.25])
        result = state_metrics(levels, masses)
        self.assertAlmostEqual(result["ground_probability"], 0.5)
        self.assertAlmostEqual(result["normalised_residual"], 0.375)

    def test_equal_expected_energy_can_have_different_fidelity(self):
        levels = np.array([-2.0, 0, 2])
        middle = state_metrics(levels, np.array([0, 1, 0]))
        extremes = state_metrics(levels, np.array([0.5, 0, 0.5]))
        self.assertEqual(middle["normalised_residual"], extremes["normalised_residual"])
        self.assertEqual(middle["ground_probability"], 0)
        self.assertEqual(extremes["ground_probability"], 0.5)

    def test_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            state_metrics(np.array([-1, 1]), np.array([0.3, 0.6]))
