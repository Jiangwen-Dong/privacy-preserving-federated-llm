import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from torch import nn
from torch.utils.data import TensorDataset
from transformers import Qwen2Config, Qwen2ForCausalLM

from fedllm.causal import (IntentTrie, decode, intent_ids, policy_losses, position_ids, response_logprobs,
                           rloo_advantages, routing_scores, supervised_losses)
from fedllm.prompt_dp import (AdapterSpace, PromptGradients, clip_and_sum, private_step, set_private_gradient,
                              trainable_linears)
from fedllm.privacy import PrivacyLedger
from fedllm.public_sft import install_generator
from fedllm.routing_beam import beam_decode
from fedllm.routing_data import pool_digest, redistribute


def tiny_model():
    torch.manual_seed(7)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=48, hidden_size=16, num_hidden_layers=2,
                                       intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
                                       pad_token_id=0, eos_token_id=1, use_cache=False))
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0,
                                          task_type=TaskType.CAUSAL_LM, target_modules=["q_proj", "v_proj"]))
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_B." in name)
    return model.eval()


class CausalTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[0, 0, 4, 5], [0, 2, 6, 7], [3, 4, 5, 6]])
        self.mask = self.ids.ne(0).long()
        self.answers = torch.tensor([[9, 1, 0], [8, 7, 1], [9, 1, 0]])

    def test_shift_mask_and_eos_match_unpadded_teacher_forcing(self):
        model = tiny_model()
        losses = supervised_losses(model, self.ids, self.mask, self.answers, 0)
        for i, (prompt, answer) in enumerate(zip(self.ids, self.answers, strict=True)):
            prompt, answer = prompt[prompt != 0], answer[answer != 0]
            inputs = torch.cat((prompt, answer))[None]
            labels = inputs.clone()
            labels[:, :len(prompt)] = -100
            torch.testing.assert_close(losses[i], model(input_ids=inputs, labels=labels).loss)

    def test_complete_replica_loads_exact_parameters_without_tensor_parallel_helpers(self):
        model = tiny_model()
        state = {k: torch.randn_like(v) for k, v in get_peft_model_state_dict(
            model, save_embedding_layers=False).items()}
        with patch("torch.distributed.is_initialized", return_value=True):
            install_generator(model, state)
        for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items():
            self.assertTrue(torch.equal(v, state[k]))
        state.pop(next(iter(state)))
        with self.assertRaises(ValueError):
            install_generator(model, state)

    def test_cached_greedy_matches_uncached_actions_through_eos(self):
        model = tiny_model()
        tokens, active = decode(model, self.ids, self.mask, 4, 1, 0)
        ids, mask = self.ids, self.mask
        for t in range(4):
            choices = model(input_ids=ids, attention_mask=mask, position_ids=position_ids(mask)).logits[:, -1].argmax(1)
            torch.testing.assert_close(tokens[active[:, t], t], choices[active[:, t]])
            ids = torch.cat((ids, tokens[:, t:t + 1]), 1)
            mask = torch.cat((mask, active[:, t:t + 1]), 1)

    def test_leave_one_out_is_prompt_local_and_exact_match_increases_probability(self):
        advantages = rloo_advantages(torch.tensor([[1., 0., 0.], [1., 1., 1.]]))
        torch.testing.assert_close(advantages, torch.tensor([[1., -0.5, -0.5], [0., 0., 0.]]))
        with self.assertRaises(ValueError):
            rloo_advantages(torch.ones(2, 1))
        logits = nn.Parameter(torch.zeros(2, 16))
        fake = lambda **kw: SimpleNamespace(logits=logits[None].repeat(2, 1, 1))
        sampled = torch.tensor([[9, 1], [7, 1]])
        with patch("fedllm.causal.decode", return_value=(sampled, sampled.ne(0))):
            policy_losses(fake, self.ids[:1], self.mask[:1], sampled[:1], 1, 0, torch.Generator(), 2).sum().backward()
        self.assertLess(logits.grad[0, 9], 0)
        self.assertGreater(logits.grad[0, 7], 0)
        torch.testing.assert_close(logits.grad[1], torch.zeros(16))

    def test_per_prompt_outer_products_match_serial_gradients_including_trajectories(self):
        for repeats in (1, 4):
            model = tiny_model()
            layers = trainable_linears(model)
            def objective(ids, mask, targets):
                ids = ids.repeat_interleave(repeats, 0)
                mask = mask.repeat_interleave(repeats, 0)
                targets = targets.repeat_interleave(repeats, 0).clone()
                if repeats > 1:
                    targets[1::repeats, 0] = 4
                scores = response_logprobs(model, ids, mask, targets, targets.ne(0)).sum(1)
                return (scores.view(-1, repeats) * torch.arange(1, repeats+1)).mean(1)

            with PromptGradients(layers, 3) as captured:
                objective(self.ids, self.mask, self.answers).sum().backward()
            serial = []
            for i in range(3):
                model.zero_grad(set_to_none=True)
                objective(self.ids[i:i+1], self.mask[i:i+1], self.answers[i:i+1]).sum().backward()
                serial.append(torch.cat([layer.weight.grad.flatten() for layer in layers]))
            expected = torch.stack(serial)
            torch.testing.assert_close(captured.records(), expected, rtol=1e-5, atol=1e-6)
            clipped = torch.stack([v * min(1., .01 / v.norm().item()) for v in expected]).sum(0)
            torch.testing.assert_close(clip_and_sum(captured.records(), .01), clipped)
            changed = captured.records().clone()
            changed[0].mul_(-10000.)
            self.assertLessEqual((clip_and_sum(changed, .01) - clipped).norm().item(), .020001)

    def test_noise_after_combining_microbatches(self):
        layers = [nn.Linear(2, 2, bias=False), nn.Linear(2, 1, bias=False)]
        ledger = PrivacyLedger(24, 4, .5, 1.25, 1e-5)
        with patch("fedllm.prompt_dp.torch.randn", return_value=torch.ones(6)) as noise:
            set_private_gradient([layer.weight for layer in layers], torch.arange(6).float(), ledger, torch.Generator())
            noise.assert_called_once()
        torch.testing.assert_close(torch.cat([layer.weight.grad.flatten() for layer in layers]),
                                   (torch.arange(6) + 1.25) / 4)

    def test_shared_prefill_matches_repeated_prompts_with_controlled_sampling(self):
        model = tiny_model()
        first = decode(model, self.ids, self.mask, 6, 1, 0, samples=4,
                       generator=torch.Generator().manual_seed(12))
        second = decode(model, self.ids.repeat_interleave(4, 0), self.mask.repeat_interleave(4, 0),
                        6, 1, 0, generator=torch.Generator().manual_seed(12))
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b)
        self.assertGreater(len(first[0][:4].unique(dim=0)), 1)
        with self.assertRaises(ValueError):
            decode(model, self.ids, self.mask, 6, 1, 0, samples=4)

    def test_batched_rollout_preserves_prompt_grouping_and_single_noise_draw(self):
        # An uneven 3-prompt batch split into two gradient batches with four actions per prompt.
        dataset = TensorDataset(self.ids, self.mask, self.answers, torch.arange(3))
        actions = self.answers.repeat_interleave(4, 0).clone()
        actions[1::4, 0] = 12
        actions[3::4, 0] = 13
        codec = SimpleNamespace(pad=0, eos=1)

        def run(width):
            model = tiny_model()
            space = AdapterSpace(trainable_linears(model))
            optimizer = torch.optim.SGD(space.parameters, lr=.01)
            ledger = PrivacyLedger(3, 3, .05, 1., 1e-5)
            chunks = [actions] if width else actions.split(8)
            draws = [(chunk, chunk.ne(0)) for chunk in chunks]
            target = "fedllm.prompt_dp.decode" if width else "fedllm.causal.decode"
            with patch("random.SystemRandom.sample", return_value=[0, 1, 2]), \
                    patch(target, side_effect=draws) as decode_call, \
                    patch("fedllm.prompt_dp.torch.randn", wraps=torch.randn) as noise:
                private_step(model, space, dataset, optimizer, ledger, codec, "rloo",
                             torch.Generator().manual_seed(8), torch.Generator().manual_seed(11),
                             microbatch=8, samples=4, rollout_prompts=width)
            self.assertEqual(ledger.steps, 1)
            self.assertEqual(noise.call_count, 1)
            self.assertEqual(decode_call.call_count, len(chunks))
            return space.vector()

        torch.testing.assert_close(run(3), run(0), rtol=0., atol=0.)

    def test_column_projection_matches_differentiation_and_averages_linearly(self):
        layers = [nn.Linear(2, 3, bias=False), nn.Linear(3, 1, bias=False)]
        space = AdapterSpace(layers, "columns")
        coefficients = torch.randn(5, requires_grad=True)
        generated = torch.cat([(base + direction * part).flatten()
                               for base, direction, part in zip(space.base, space.directions,
                                                                coefficients.split([2, 3]), strict=True)])
        records = torch.randn(3, len(generated))
        reference = torch.stack([torch.autograd.grad((generated * record).sum(), coefficients,
                                                     retain_graph=True)[0] for record in records])
        torch.testing.assert_close(reference, space.project(records))
        vectors = torch.randn(3, 5)
        states = []
        for vector in vectors:
            space.load(vector)
            states.append(torch.cat([weight.flatten() for weight in space.weights]))
        space.load(vectors.mean(0))
        torch.testing.assert_close(torch.cat([w.flatten() for w in space.weights]), torch.stack(states).mean(0))

    def test_invalid_response_counts_as_false_negative(self):
        answers = self.answers[:2]
        observed = intent_ids(torch.tensor([[9, 1, 0], [8, 7, 0], [8, 7, 1]]), answers)
        self.assertEqual(observed.tolist(), [0, 2, 1])
        report = routing_scores(torch.tensor([0, 0, 1]), observed, 2)
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], 5 / 6)
        self.assertAlmostEqual(report["validity"], 2 / 3)

    def test_constraint_supports_prefixes_and_disallows_training_on_a_masked_policy(self):
        answers = torch.tensor([[9, 1, 0], [9, 7, 1], [6, 1, 0]])
        trie = IntentTrie(answers, 1, 0, "cpu")
        logits = torch.zeros(3, 12)
        logits[:, 11] = 100
        logits[0:2, 9] = 5
        logits[1, 7] = 2
        logits[2, 6] = 3
        choice, state = trie.greedy(logits, torch.zeros(3, dtype=torch.long))
        self.assertEqual(choice.tolist(), [9, 9, 6])
        choice, state = trie.greedy(logits, state)
        self.assertEqual(choice.tolist(), [1, 7, 1])
        with self.assertRaises(ValueError):
            decode(None, self.ids, self.mask, 3, 1, 0, generator=torch.Generator(), trie=trie)

    def test_beam_matches_greedy_and_exhaustive_sequence_scores(self):
        model = tiny_model()
        answers = torch.tensor([[9, 1, 0], [9, 7, 1], [6, 1, 0], [6, 2, 1], [6, 3, 1]])
        trie = IntentTrie(answers, 1, 0, "cpu")
        greedy, _ = decode(model, self.ids, self.mask, 3, 1, 0, trie=trie)
        guess, _ = beam_decode(model, self.ids, self.mask, answers, trie, 1, 0, beams=1)
        self.assertTrue(torch.equal(guess, intent_ids(greedy, answers)))
        best, score = beam_decode(model, self.ids, self.mask, answers, trie, 1, 0, beams=len(answers))
        exact = torch.stack([
            response_logprobs(model, self.ids, self.mask, row.repeat(3, 1), row.ne(0).repeat(3, 1)).sum(1)
            for row in answers
        ], dim=1)
        self.assertTrue(torch.equal(best, exact.argmax(1)))
        torch.testing.assert_close(score, exact.max(1).values)
        first, before, second, after = beam_decode(model, self.ids, self.mask, answers, trie, 1, 0,
                                                  beams=len(answers), runner_up=True)
        self.assertTrue(torch.equal(best, first))
        self.assertTrue(torch.equal(score, before))
        self.assertFalse(second.eq(first).any())
        torch.testing.assert_close(after, exact.topk(2, dim=1).values[:, 1])
        torch.testing.assert_close(after, exact.gather(1, second[:, None])[:, 0])
        with self.assertRaises(ValueError):
            beam_decode(model, self.ids, self.mask, answers, trie, 1, 0, beams=1, runner_up=True)

    def test_distribution_controls(self):
        shards = [[{"text": f"{i}-{j}", "label": j % 7} for j in range(n)]
                  for i, n in enumerate([37, 45, 48])]
        for kind in ("blocks", "stratified", "six", "volume"):
            changed = redistribute(shards, kind, 42)
            self.assertEqual(pool_digest(shards), pool_digest(changed))
            self.assertEqual(changed, redistribute(shards, kind, 42))
            if kind in ("blocks", "stratified"):
                self.assertEqual(list(map(len, changed)), [37, 45, 48])
            if kind == "six":
                for site in range(3):
                    self.assertEqual(pool_digest([shards[site]]), pool_digest(changed[2*site:2*site+2]))
