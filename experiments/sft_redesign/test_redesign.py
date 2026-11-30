import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluate import decision
from streaming_guard import StreamingGuardEngine
from vllm import SamplingParams


class RedesignTests(unittest.TestCase):
    def test_out_of_order_completion_is_saved_by_id(self):
        wrapper = StreamingGuardEngine.__new__(StreamingGuardEngine)
        wrapper.loop = asyncio.new_event_loop()
        wrapper.counter = 0
        wrapper.engine = None
        callbacks = []
        received = []

        async def mock(_engine, prompt, params, qid, guard, adapter):
            received.append((qid, params, guard))
            await asyncio.sleep(prompt)
            return qid

        try:
            with patch("streaming_guard.guarded_generate", mock):
                params = [SamplingParams(seed=3407), SamplingParams(seed=42)]
                outputs = wrapper.generate([.01, 0], params, request_ids=["a","b"],
                                           on_result=lambda key,value: callbacks.append((key,value)))
            self.assertEqual(outputs, ["a","b"])
            self.assertEqual(callbacks,[("b","b"),("a","a")])
            self.assertEqual([p.seed for _,p,_ in received],[3407,42])
            self.assertIsNot(received[0][2],received[1][2])
            self.assertIsNot(received[0][1],params[0])
        finally:
            wrapper.loop.close()

    def test_explicit_tag_before_think_close(self):
        row=dict(annotation=dict(question="Question",answer="B",A="One",B="Two"),
                 result=dict(gen_raw="<think>Maybe A.\nFinal answer: <answer>B</answer></think>"),
                 finish_reason="stop")
        wrong_schema=lambda task: {"raw":'{"status":"incorrect","answer":"B","reason":"status"}',"finish":"stop"}
        out=decision(row,wrong_schema)
        self.assertEqual(out["prediction"],"B")
        self.assertTrue(out["correct"])
        self.assertTrue(out["task"]["candidate_response"].endswith("</think>"))
        self.assertNotIn("accepted_answers",out["task"])
        row["annotation"]["answer"]="A"
        out=decision(row,wrong_schema)
        self.assertEqual(out["prediction"],"B")
        self.assertFalse(out["correct"])

if __name__=="__main__":
    unittest.main()
