import tempfile
import unittest
from pathlib import Path

import torch
from peft import get_peft_model_state_dict

from fedllm.data import synthetic_data
from fedllm.lora_evaluate import checkpoint_tensors, install_tensors, mean_tensors, site_macro_f1
from fedllm.model import build_model


class LoraEvaluateTests(unittest.TestCase):
    def test_one_time_average_reloads_the_saved_trainable_tensors(self):
        model = build_model("synthetic", synthetic_data(0, 42, 8), torch.device("cpu"))
        expected = {key: value.clone() for key, value in get_peft_model_state_dict(model).items()}
        trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "node-0"
            second = Path(directory) / "node-1"
            model.save_pretrained(first / "adapter", save_embedding_layers=False)
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.requires_grad:
                        parameter.add_(0.25)
            model.save_pretrained(second / "adapter", save_embedding_layers=False)
            average = mean_tensors([
                checkpoint_tensors(path, expected, trainable_count) for path in (first, second)
            ])
        install_tensors(model, average)
        for key, weight in get_peft_model_state_dict(model).items():
            torch.testing.assert_close(weight, expected[key] + 0.125)

    def test_site_macro_f1_reweights_label_rows(self):
        confusion = torch.tensor([[8, 2], [4, 6]])
        observed = site_macro_f1(confusion, torch.tensor([6, 2]))
        self.assertAlmostEqual(observed, (9.6 / 11.6 + 2.4 / 4.4) / 2)


if __name__ == "__main__":
    unittest.main()
