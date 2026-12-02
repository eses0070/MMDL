"""Exercise the pinned vLLM batch adapter with the actual Qwen vocabulary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality

from run_validation import FORCE, PARAM, PREFIX, inspect_output, pilot, messages_for, PREPARED, rows_from
from force_answer import ForceAnswerMask, complete_open


class TestForceAnswer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.catalog = pilot.block_tokens()
        model = SimpleNamespace(tokenizer=str(pilot.STUDENT), get_vocab_size=lambda: 151936)
        cls.processor = ForceAnswerMask(SimpleNamespace(model_config=model), torch.device("cpu"), False)
        cls.blocked = [row["id"] for row in cls.catalog["blocked"]]
        cls.eos = cls.tokenizer.eos_token_id
        cls.prefix = cls.tokenizer.encode(PREFIX, add_special_tokens=False)

    def parameters(self, at, choices):
        return SamplingParams(max_tokens=8192, extra_args={
            PARAM: self.blocked, FORCE: dict(at=at, choices=choices)
        })

    def test_real_token_catalog(self):
        old = json.loads((Path(pilot.__file__).parents[1] / "records/run_config.json").read_text())
        self.assertEqual(self.catalog["blocked_ids_sha256"], old["blocked_ids_sha256"])

    def test_request_states_after_batch_slot_swap(self):
        vocab = self.processor.vocab_size
        at = 7500
        reasoning = [7] * (at - 1)
        mc = [7] * at
        open_ids = [7] * at + self.prefix
        params = self.parameters(at, [])
        self.processor.update_state(BatchUpdate(3, [], [
            (0, params, [], reasoning), (1, self.parameters(at, ["A", "C"]), [], mc),
            (2, params, [], open_ids),
        ], []))
        scores = self.processor.apply(torch.zeros(3, vocab))
        self.assertTrue(torch.isneginf(scores[0, self.blocked]).all())
        self.assertTrue(torch.isfinite(scores[0, self.eos]))
        self.assertEqual(torch.isfinite(scores[1]).nonzero().flatten().tolist(), [self.prefix[0]])
        self.assertTrue(torch.isneginf(scores[2, self.eos]))
        self.processor.update_state(BatchUpdate(3, [], [], [(0, 1, MoveDirectionality.SWAP)]))
        mc.extend(self.prefix)
        scores = self.processor.apply(torch.zeros(3, vocab))
        candidate_ids = torch.isfinite(scores[0]).nonzero().flatten().tolist()
        self.assertEqual({self.tokenizer.decode([x]).strip() for x in candidate_ids}, {"A", "C"})
        mc.append(self.tokenizer.encode(" C", add_special_tokens=False)[0])
        open_ids.extend(self.tokenizer.encode(" 42\n", add_special_tokens=False))
        scores = self.processor.apply(torch.zeros(3, vocab))
        self.assertEqual(torch.isfinite(scores[0]).nonzero().flatten().tolist(), [self.eos])
        self.assertEqual(torch.isfinite(scores[2]).nonzero().flatten().tolist(), [self.eos])

    def test_answer_transition_without_nowait_preserves_reasoning_logits(self):
        at = 1900
        params = SamplingParams(max_tokens=2000, extra_args={FORCE: dict(at=at, choices=["A", "C"])})
        decoder = self.processor.new_req_logits_processor(params)
        scores = torch.zeros(self.processor.vocab_size)
        blocked = self.blocked[0]
        scores[blocked] = 1
        self.assertTrue(torch.equal(decoder([7] * (at - 1), scores.clone()), scores))

        reasoning = [7] * at
        forced = decoder(reasoning, scores.clone())
        self.assertEqual(torch.isfinite(forced).nonzero().flatten().tolist(), [self.prefix[0]])
        candidate = self.tokenizer.encode(" C", add_special_tokens=False)[0]
        scores[candidate] = 5
        self.assertEqual(int(decoder(reasoning + self.prefix, scores.clone()).argmax()), candidate)
        done = decoder(reasoning + self.prefix + [candidate], scores.clone())
        self.assertEqual(torch.isfinite(done).nonzero().flatten().tolist(), [self.eos])

    def test_only_post_prefix_output_counts(self):
        prefix = self.prefix
        final = self.tokenizer.encode(" C", add_special_tokens=False)
        box = self.tokenizer.encode(r" \boxed{42}", add_special_tokens=False)
        for ids, finish, options, success in (
            (prefix + [self.eos], "stop", {"C": "choice"}, False),
            (prefix + final, "length", {"C": "choice"}, False),
            (prefix + final + [self.eos], "stop", {"C": "choice"}, True),
            (prefix + box + [self.eos], "stop", {}, True),
        ):
            answer = SimpleNamespace(text=self.tokenizer.decode(ids), token_ids=ids, finish_reason=finish)
            checked = inspect_output(answer, self.tokenizer, 0, options, self.blocked)
            self.assertEqual(checked["forced_answer_success"], success)
        self.assertFalse(complete_open("the final answer is:"))
        self.assertFalse(complete_open(r"\boxed{42"))
        self.assertFalse(complete_open("2 /"))

    def test_guard_is_scoped_to_reasoning(self):
        from unittest.mock import patch
        def repeated(_guard, _text, _size):
            return {"detected": True}
        with patch("force_answer.RepetitionGuard.check", repeated):
            processor = self.processor.new_req_logits_processor(self.parameters(1200, []))
            logits = torch.zeros(self.processor.vocab_size)
            self.assertEqual(int(processor([7] * 1024, logits).argmax()), self.tokenizer.pad_token_id)
            logits.zero_()
            self.assertEqual(int(processor([7] * 1200, logits).argmax()), self.prefix[0])
            logits.zero_()
            final = [7] * 1200 + self.prefix + self.tokenizer.encode(" 42\n", add_special_tokens=False)
            self.assertEqual(int(processor(final, logits).argmax()), self.eos)

    def test_checkpoint_resume_preserves_completed_rows(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "predictions.jsonl"
            checkpoint.write_bytes(b'{"question_id":"completed"}\n{"question_id":"interrupted')
            records = pilot.indexed(checkpoint, repair=True)
            self.assertEqual(list(records), ["completed"])
            self.assertTrue(checkpoint.read_bytes().endswith(b"\n"))

    def test_validation_images_match_historical_paths(self):
        for row in rows_from(PREPARED / "validation.jsonl"):
            messages = messages_for(row)
            paths = [Path(p["image"]) for turn in messages for p in turn["content"] if p["type"] == "image"]
            self.assertGreater(len(paths), 0)
            self.assertTrue(all(path.is_file() for path in paths))


if __name__ == "__main__":
    unittest.main()
