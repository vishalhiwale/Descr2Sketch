import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import torch
from src.latent.gender_editor import GenderPresentationEditor, MALE_INDEX


class TinyGenerator:
    def synthesis(self, w, noise_mode='const'):
        value = torch.tanh(w.mean(dim=(1, 2)))[:, None, None, None]
        return value.expand(-1, 3, 32, 32)


class CorrelatedClassifier(torch.nn.Module):
    def forward(self, x):
        logits = x.new_zeros((x.shape[0], 40))
        male = x[:, 0].mean(dim=(1, 2)) * 0.3
        logits[:, MALE_INDEX] = male
        # Deliberately correlated non-target label to exercise the rollback gate.
        logits[:, 0] = male * 4.0
        return logits


class GenderEditorSafetyTests(unittest.TestCase):
    def test_rejected_edit_returns_original_latent_and_comparison(self):
        device = torch.device('cpu')
        editor = GenderPresentationEditor(TinyGenerator(), CorrelatedClassifier(), device)
        original = torch.full((1, 18, 512), -0.2, dtype=torch.float32)
        result = editor.edit(
            original, 'masculine', strength=0.75, steps=2,
            max_non_target_mean_drift=0.0,
            max_non_target_single_drift=0.0,
        )
        self.assertFalse(result['metrics']['accepted'])
        self.assertTrue(torch.equal(result['w_plus'], original))
        self.assertIsNotNone(result['comparison_image'])
        self.assertEqual(result['metrics']['final_male_probability'], result['metrics']['base_male_probability'])


if __name__ == '__main__':
    unittest.main()
