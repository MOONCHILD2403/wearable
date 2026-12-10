"""
Unit and Integration Test Suite for SensorLM PyTorch Implementation.
"""

import sys
import os
import unittest
import torch
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from sensorlm import SensorLMConfig, SensorLM, SensorDataGenerator, CSVWearableDatasetLoader
from sensorlm.encoder import WearableSensorEncoder
from sensorlm.projection import CrossModalProjection
from sensorlm.decoder import SensorLMDecoder, HealthSensorTokenizer

class TestSensorLM(unittest.TestCase):

    def setUp(self):
        self.config = SensorLMConfig(
            in_channels=5,
            seq_len=600,
            patch_size=10,
            embed_dim=256
        )
        self.model = SensorLM(self.config)
        self.generator = SensorDataGenerator(self.config)

    def test_encoder_shapes(self):
        dummy_sensor = torch.randn(2, 5, 600)
        encoder_out = self.model.sensor_encoder(dummy_sensor)
        expected_shape = (2, 61, 256)
        self.assertEqual(encoder_out.shape, expected_shape)
        print("[OK] Encoder output shape verified:", encoder_out.shape)

    def test_projection_layer(self):
        proj = CrossModalProjection(self.config)
        sensor_feats = torch.randn(2, 256)
        text_feats = torch.randn(5, 256)
        
        s_norm = proj.project_sensor(sensor_feats)
        t_norm = proj.project_text(text_feats)
        
        self.assertTrue(torch.allclose(torch.norm(s_norm, dim=-1), torch.ones(2), atol=1e-3))
        self.assertTrue(torch.allclose(torch.norm(t_norm, dim=-1), torch.ones(5), atol=1e-3))
        
        logits = proj.compute_similarity(s_norm, t_norm)
        self.assertEqual(logits.shape, (2, 5))
        print("[OK] Projection & similarity logit computation verified.")

    def test_zero_shot_inference(self):
        signal_np, label = self.generator.generate_sample("running", seed=42)
        sensor_tensor = self.generator.to_tensor(signal_np)
        
        preds = self.model.predict_zero_shot(sensor_tensor)
        self.assertIsInstance(preds, dict)
        self.assertGreater(len(preds), 0)
        
        prob_sum = sum(preds.values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)
        print("[OK] Zero-shot activity recognition verified. Top class:", list(preds.keys())[0])

    def test_caption_generation(self):
        signal_np, label = self.generator.generate_sample("sleeping", seed=42)
        sensor_tensor = self.generator.to_tensor(signal_np)
        
        caption = self.model.generate_sensor_caption(sensor_tensor, raw_signal_np=signal_np)
        self.assertIsInstance(caption, str)
        self.assertIn("SensorLM Analysis", caption)
        print("[OK] Sensor caption generation verified:", caption)

    def test_csv_loader(self):
        import tempfile
        import pandas as pd
        
        df = pd.DataFrame({
            'accel_x': np.random.randn(600),
            'accel_y': np.random.randn(600),
            'accel_z': np.random.randn(600),
            'heart_rate': np.full(600, 75.0),
            'temp': np.full(600, 34.0)
        })
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            df.to_csv(f.name, index=False)
            temp_path = f.name
            
        loader = CSVWearableDatasetLoader(self.config)
        tensor, raw_np = loader.load_from_csv(
            temp_path,
            channel_columns=['accel_x', 'accel_y', 'accel_z', 'heart_rate', 'temp']
        )
        self.assertEqual(tensor.shape, (1, 5, 600))
        os.remove(temp_path)
        print("[OK] CSV Loader test passed.")

if __name__ == "__main__":
    unittest.main(verbosity=2)
