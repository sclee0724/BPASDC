import unittest

import torch

from v913_radio import PADCCodebook, normalize_points


class PADCCodebookTest(unittest.TestCase):
    def test_noiseless_each_q_and_same_symbol_count(self):
        for q in (64, 128, 256):
            with self.subTest(q=q):
                radio = PADCCodebook(q, "cpu", 16).eval()
                points = normalize_points(radio.codebook.detach()).repeat(256 // q, 1)
                z = points.reshape(1, 8, 8, 8)
                noise = torch.zeros(1, 256, 2)
                pilots = torch.zeros(1, 16, 2)
                result = radio(z, 60, "awgn", noise=noise, pilot_noise=pilots)
                self.assertEqual(result.tx_bits.shape, (1, 256, q.bit_length() - 1))
                self.assertEqual(float(result.bit_error_rate[0]), 0.)
                self.assertEqual(float(result.symbol_error_rate[0]), 0.)
                torch.testing.assert_close(result.latent, z, atol=.001, rtol=0)
                torch.testing.assert_close(result.transmit_power, torch.ones(1))

    def test_image_and_bit_losses_train_encoder_codebook_and_llr_head(self):
        torch.manual_seed(17)
        radio = PADCCodebook(128, "cpu", 16)
        z = torch.randn(2, 6, 8, 8).requires_grad_()
        result = radio(z, torch.tensor([10., 20.]), "rayleigh", *radio.draws(2, "cpu", 42))
        (result.latent.square().mean() + result.bit_loss).backward()
        for grad in (z.grad, radio.codebook.grad, radio.receiver[-1].weight.grad):
            self.assertTrue(bool(grad.isfinite().all()))
            self.assertGreater(float(grad.abs().max()), 0.)

    def test_tx_gain_uses_rate_and_snr_only(self):
        radio = PADCCodebook(64, "cpu", 16)
        with torch.no_grad():
            radio.log_scale_grid[0] = torch.log(torch.tensor([1., 4., 9.]))
        scale = radio.transmit_scale(6, torch.tensor([10., 12.5, 15., 20.])).flatten()
        torch.testing.assert_close(scale, torch.tensor([1., 2., 4., 9.]))
        torch.testing.assert_close(radio.transmit_scale(7, torch.tensor([10., 15., 20.])),
                                   torch.ones(3, 1))
