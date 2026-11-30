"""NoWait and single-request answer transition for the vLLM V1 batch sampler."""
from enum import Enum
import re

import torch
from transformers import AutoTokenizer

from nowait_mask import NoWaitMask, PARAM
from repetition_guard import RepetitionGuard, POLICY

FORCE = "mmdl_force_answer"
PREFIX = "\n\nTherefore, the final answer is:"


class Phase(str, Enum):
    REASONING = "REASONING"
    FORCE_PREFIX = "FORCE_PREFIX"
    FINAL_ANSWER = "FINAL_ANSWER"
    FINISHED = "FINISHED"


def phase(ids, boundary, prefix_length, stop_ids):
    if len(ids) < boundary:
        return Phase.REASONING
    if len(ids) < boundary + prefix_length:
        return Phase.FORCE_PREFIX
    if len(ids) > boundary + prefix_length and ids[-1] in stop_ids:
        return Phase.FINISHED
    return Phase.FINAL_ANSWER


def complete_open(text):
    """Accept a standalone value or a closed expression, without judging correctness."""
    text = text.strip()
    if not text or "\ufffd" in text:
        return False
    text = re.sub(r"^\s*<answer>\s*|\s*</answer>\s*$", "", text, flags=re.I)
    text = text.strip().strip("*`").strip()
    if not re.search(r"[^\W_]", text):
        return False
    if re.fullmatch(r"(?:therefore,? )?(?:the )?(?:final )?(?:answer|result)(?: is)?\s*[:=]?", text, re.I):
        return False
    if (re.search(r"(?:[=+×÷/\-,:\\]|\b(?:and|or|is|the|of))\s*$", text, re.I)
            or any(text.count(a) != text.count(b) for a, b in ("()", "[]", "{}"))
            or len(re.findall(r"(?<!\\)\$", text)) % 2):
        return False
    if re.search(r"<[^>]*$|<think>|</think>|<answer>|</answer>", text, re.I):
        return False
    if re.fullmatch(r"\\(?:boxed|text|mathrm)\s*\{\s*\}", text):
        return False
    return True


class ForceAnswerMask(NoWaitMask):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        self.tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.eos = self.tokenizer.eos_token_id
        self.guard_eos = self.tokenizer.pad_token_id
        self.special = set(self.tokenizer.all_special_ids)
        self.special.update(i for i, token in self.tokenizer.added_tokens_decoder.items()
                            if token.special and i < self.vocab_size)

    @classmethod
    def validate_params(cls, params):
        super().validate_params(params)
        spec = (params.extra_args or {}).get(FORCE)
        if spec is None:
            return
        at, choices = spec["at"], spec["choices"]
        if (type(at) is not int or at < 0 or at >= params.max_tokens
                or not isinstance(choices, list) or len(choices) != len(set(choices))
                or any(not re.fullmatch(r"[A-Z]", c) for c in choices)):
            raise ValueError("Invalid answer-transition parameters")
        if not (params.extra_args or {}).get(PARAM) or params.ignore_eos or params.stop:
            raise ValueError("Answer transition requires NoWait, model EOS and no text stop strings")

    def new_req_logits_processor(self, params):
        no_wait = super().new_req_logits_processor(params)
        spec = (params.extra_args or {}).get(FORCE)
        if spec is None:
            return no_wait
        self.validate_params(params)
        boundary = spec["at"]
        if boundary + len(self.prefix) + 2 > params.max_tokens:
            raise ValueError("No space for the answer and EOS")
        stop_ids = self.special | set(params.stop_token_ids or []) | {self.eos}
        suppressed = torch.tensor(sorted(stop_ids), device=self.device)
        other_stops = torch.tensor(sorted(stop_ids - {self.eos}), device=self.device)
        guard = RepetitionGuard()
        choices = sorted({ids[0] for letter in spec["choices"] for text in (letter, " " + letter)
                          if len(ids := self.tokenizer.encode(text, add_special_tokens=False)) == 1})
        allowed = torch.tensor(choices, device=self.device, dtype=torch.long)
        if spec["choices"] and not choices:
            raise ValueError("No tokenizer representations for choices")

        def emit(logits, token):
            logits.fill_(float("-inf"))
            logits[token] = 0
            return logits

        def decoding(ids, logits):
            state = phase(ids, boundary, len(self.prefix), stop_ids)
            if state is Phase.REASONING:
                if (len(ids) >= POLICY["min_tokens"]
                        and len(ids) - guard.last_check >= POLICY["check_every_tokens"]):
                    text = self.tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
                    if guard.check(text, len(ids)):
                        return emit(logits, self.guard_eos)
                return no_wait(ids, logits)
            if state is Phase.FORCE_PREFIX:
                return emit(logits, self.prefix[len(ids) - boundary])
            if state is Phase.FINISHED:
                return emit(logits, self.eos)
            tail = ids[boundary + len(self.prefix):]
            if choices:
                if tail:
                    return emit(logits, self.eos)
                choice_logits = logits.index_select(0, allowed)
                logits.fill_(float("-inf"))
                return logits.index_copy_(0, allowed, choice_logits)
            text = self.tokenizer.decode(tail, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
            ready = complete_open(text)
            if ready and (text.endswith(("\n", "</answer>")) or text.endswith("</answer> ")):
                return emit(logits, self.eos)
            if ready:
                return logits.index_fill_(0, other_stops, float("-inf"))
            return logits.index_fill_(0, suppressed, float("-inf"))

        return decoding
