import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fedllm.idle_run import launch


class IdleLaunchTests(unittest.TestCase):
    def test_recheck_rejects_a_newly_busy_gpu_and_never_launches_on_card_three(self):
        attempts = [[(0, "GPU-a")], [(3, "GPU-b")], [(7, "GPU-c")]]
        observations = [{}, {3: "GPU-b"}, {7: "GPU-c"}]
        with tempfile.TemporaryDirectory() as home, patch("fedllm.idle_run.Path.home", return_value=Path(home)), \
                patch("fedllm.idle_run.choose_cards", side_effect=attempts), \
                patch("fedllm.idle_run.idle_cards", side_effect=observations), \
                patch("fedllm.idle_run.subprocess.run", return_value=SimpleNamespace(returncode=0)) as execute:
            log = io.StringIO()
            self.assertEqual(launch(1, ["fake-command"], log=log), 0)
            execute.assert_called_once()
            self.assertEqual(execute.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-c")
            self.assertEqual(json.loads(log.getvalue())["devices"], [[7, "GPU-c"]])
