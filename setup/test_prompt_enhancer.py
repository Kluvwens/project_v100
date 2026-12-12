"""Exercise Magic Prompt control flow with synthetic captions and no server, GPU or uploads."""
import io
import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

api = types.SimpleNamespace(ComfyNode=object, Schema=object, Autogrow=types.SimpleNamespace(Type=dict),
                            NodeOutput=lambda text: types.SimpleNamespace(result=[text]))
management = Mock()
ideo = types.SimpleNamespace(ELEMENT_KEYS=["type", "text", "desc"],
                             INSTRUCTION_KEYS=["high_level_instruction", "content_change_instructions"])
with patch.dict(sys.modules, {"comfy": types.SimpleNamespace(model_management=management),
                              "comfy.model_management": management, "comfy_extras": types.SimpleNamespace(nodes_ideogram4=ideo),
                              "comfy_api.latest": types.SimpleNamespace(ComfyExtension=object, io=api)}):
    import ideogram_magic_fast as node

pe = node.prompt_enhancer


def response(description="A man wearing a shirt", title="A painted illustration", text=""):
    elements = [{"type": "obj", "desc": d} for d in (description, "Tree", "Bench", "Grass")]
    if text:
        elements.append({"type": "text", "text": text, "desc": "Sign reading " + text})
    return json.dumps({"aspect_ratio": "auto", "high_level_description": title,
                       "compositional_deconstruction": {"background": "Park", "elements": elements}})


class PromptChecks(unittest.TestCase):
    def test_no_implicit_opt_in(self):
        for prompt in ["striped shirt", "cumulus clouds", "bare branches", "no nudity", "not naked", "a comic strip"]:
            chat = Mock(return_value=response("A nude man"))
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                pe.caption(chat, prompt, 2)
            self.assertEqual([call.args[3] for call in chat.call_args_list], [2, 1002, 2002])

    def test_letter_case(self):
        cap, reasons = pe.caption(Mock(return_value=response(text="openai")), 'A sign saying "OpenAI"', 1)
        self.assertIn('"text":"OpenAI"', cap)
        self.assertNotIn("openai", cap)
        self.assertFalse(reasons)

    def test_opaque_scene(self):
        cap, reasons = pe.caption(Mock(return_value=response(title="Painted illustration, transparent background")),
                                  "A cafe", 1)
        self.assertNotIn("transparent background", cap)
        self.assertEqual(len(reasons), 2)

    def test_truncation(self):
        for r in [{"choices": [{"finish_reason": "length"}]}, {"truncated": True}, {"stop_type": "limit"}]:
            with patch.object(node.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(r).encode())):
                with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                    node._post("http://localhost", {})

    def test_cancel_cleans_up(self):
        with patch.object(node, "LlamaServer") as server, patch.object(node, "LOG", ""):
            srv = server.return_value
            srv.wait.return_value = 0
            srv.url = "http://localhost"
            with patch.object(management, "throw_exception_if_processing_interrupted", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    node.Ideogram46MagicPromptFast.execute("park", 2, keep_words=True)
            self.assertFalse(server.call_args.kwargs["keep_words"])
            self.assertEqual(server.call_args.kwargs["ctx"], 16384)
            srv.stop.assert_called_once()

    def test_accepted_retry(self):
        chat = Mock(side_effect=[response("A nude man"), response()])
        cap, reasons = pe.caption(chat, "A striped shirt", 1)
        self.assertNotIn("nude", cap)
        self.assertEqual(len(reasons), 1)


if __name__ == "__main__":
    unittest.main()
