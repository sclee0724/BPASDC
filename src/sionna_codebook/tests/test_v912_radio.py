"""Check true QAM signaling, paired channel panels and end-to-end gradients."""

import unittest
from unittest.mock import patch

import torch
from sionna.phy.object import Object

from v912_radio import SionnaQAM, _sionna_device_name


class SionnaRadioTest(unittest.TestCase):
    def test_unindexed_cuda_resolves_to_sionna_device_name(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=3),
              patch.object(torch.cuda, "current_device", return_value=0) as current_device):
            with self.assertRaisesRegex(ValueError, "Invalid device: cuda"):
                Object(device="cuda")
            self.assertEqual(Object(device=_sionna_device_name(torch.device("cuda"))).device, "cuda:0")
            self.assertEqual(Object(device=_sionna_device_name("cuda:2")).device, "cuda:2")
            self.assertEqual(_sionna_device_name("cpu"), "cpu")
            current_device.assert_called_once_with()

    def test_noiseless_gray_qam_and_zero_initialized_receiver(self):
        for bits_per_symbol in (4, 6):
            with self.subTest(bits_per_symbol=bits_per_symbol):
                radio = SionnaQAM(bits_per_symbol)
                z = torch.view_as_real(radio.points.repeat(192 // len(radio.points))).reshape(1, 6, 8, 8)
                noise = torch.zeros(1, 192, 2)
                no_pilot_noise = torch.zeros(1, 16, 2)
                app = radio(z, 25.0, "awgn", noise=noise, pilot_noise=no_pilot_noise, neural=False)
                learned = radio(z, 25.0, "awgn", noise=noise, pilot_noise=no_pilot_noise)
                self.assertEqual(learned.tx_bits.shape, (1, 192, bits_per_symbol))
                self.assertEqual(learned.latent.shape, z.shape)
                self.assertEqual(float(learned.bit_error_rate[0]), 0)
                self.assertEqual(float(learned.symbol_error_rate[0]), 0)
                torch.testing.assert_close(learned.symbol_logits, app.symbol_logits, rtol=0, atol=0)
                torch.testing.assert_close(learned.transmit_power, torch.ones(1))

    def test_shared_channel_panels_replay_by_image_and_rate(self):
        radio = SionnaQAM()
        noise, h, pilots = radio.draws(3, "cpu", 42)
        same = radio.draws(3, "cpu", 42)
        for a, b in zip((noise, h, pilots), same):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        z = torch.zeros(3, 8, 8, 8)
        result = radio(z, 12.0, "rayleigh", noise, h, pilots, metrics=False)
        shard = radio(z[1:2], 12.0, "rayleigh", noise[1:2], h[1:2], pilots[1:2], metrics=False)
        low_rate = radio(z[:, :6], 12.0, "rayleigh", noise, h, pilots, metrics=False)
        torch.testing.assert_close(result.latent[1:2], shard.latent)
        torch.testing.assert_close(result.latent[:, :6], low_rate.latent)
        self.assertIsNone(result.bit_loss)
        _, ber, ser = radio.metrics(result.symbol_logits, result.tx_bits, result.tx_indices, loss=False)
        self.assertEqual(ber.shape, (3,))
        self.assertEqual(ser.shape, (3,))

    def test_image_and_bit_objectives_backpropagate(self):
        radio = SionnaQAM()
        rng = torch.Generator().manual_seed(4)
        z = torch.randn((2, 6, 8, 8), generator=rng).requires_grad_()
        result = radio(z, torch.tensor([7.0, 12.0]), "rayleigh", *radio.draws(2, "cpu", 42))
        (result.latent.square().mean() + result.bit_loss).backward()
        self.assertTrue(bool(z.grad.isfinite().all()))
        self.assertGreater(float(z.grad.abs().max()), 0)
        self.assertGreater(float(radio.receiver[-1].weight.grad.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
