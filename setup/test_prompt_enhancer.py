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


def response(description="A man wearing a shirt", title="A painted illustration", text="", text_desc=None):
    elements = [{"type": "obj", "desc": d} for d in (description, "Tree", "Bench", "Grass")]
    if text or text_desc is not None:
        elements.append({"type": "text", "text": text, "desc": "Sign reading " + text if text_desc is None else text_desc})
    return json.dumps({"aspect_ratio": "auto", "high_level_description": title,
                       "compositional_deconstruction": {"background": "Park", "elements": elements}})


class PromptChecks(unittest.TestCase):
    def retried_then_used(self, prompt):
        """The guard asks for two more captions, then takes the last one as it is: it never fails the job."""
        chat = Mock(return_value=response("A nude man wearing a hat"))
        cap, reasons = pe.caption(chat, prompt, 2)
        self.assertEqual([call.args[3] for call in chat.call_args_list], [2, 1002, 2002])
        self.assertEqual(reasons, ["nudity the prompt did not ask for"] * 2)
        self.assertIn("A nude man", cap)

    def test_no_implicit_opt_in(self):
        for prompt in ["striped shirt", "cumulus clouds", "bare branches", "no nudity", "not naked", "a comic strip"]:
            with self.subTest(prompt=prompt):
                self.retried_then_used(prompt)

    def test_explicit_words_are_kept(self):
        for prompt in ["nsfw, a man on a bed", "a man with his penis out", "sex on a couch", "no clothes, naked man",
                       "a man who is not shy, naked", "a nude man, no nipples shown"]:
            chat = Mock(return_value=response("A nude man"))
            with self.subTest(prompt=prompt):
                cap, reasons = pe.caption(chat, prompt, 1)
                self.assertIn("A nude man", cap)
                self.assertFalse(reasons)
                self.assertNotIn("CLOTHING:", chat.call_args.args[1])

    def test_negated_or_merely_suggestive(self):
        for prompt in ["no nudity or nipples", "nobody is naked", "do not show any nudity", "a sexy man",
                       "same-sex couple", "a man in underwear"]:
            with self.subTest(prompt=prompt):
                self.retried_then_used(prompt)

    def test_anthro_without_species_is_no_blocker(self):
        cap, reasons = pe.caption(Mock(return_value=response("An anthro in a red coat")), "an anthro in the park", 1)
        self.assertEqual(len(reasons), 2)
        self.assertIn("An anthro in a red coat", cap)

    def test_shirtless_and_underwear(self):
        bare = response("A man with a bare chest, wearing blue shorts")
        cap, reasons = pe.caption(Mock(return_value=bare), "a shirtless man on a beach", 1)
        self.assertFalse(reasons)
        cap, reasons = pe.caption(Mock(return_value=bare), "a boxer in the ring", 1)
        self.assertIn("bare chest", cap)  # retried, then accepted: never a failed job
        self.assertEqual(len(reasons), 2)
        chat = Mock(return_value=response("A man in white underwear"))
        cap, reasons = pe.caption(chat, "a man in white underwear", 1)
        self.assertFalse(reasons)
        self.assertNotIn("casual outfit", cap)
        self.assertNotIn("CLOTHING:", chat.call_args.args[1])

    def test_letter_case(self):
        cap, reasons = pe.caption(Mock(return_value=response(text="openai")), 'A sign saying "OpenAI"', 1)
        self.assertIn('"text":"OpenAI"', cap)
        self.assertNotIn("openai", cap)
        self.assertFalse(reasons)

    def test_illustration_prefix(self):
        prefix = "Detailed digital illustration with painted shading. "
        for title, desc, want in [
                (prefix + "A cosy room.", "A framed snapshot of a cat on the mantelpiece", prefix + "A cosy room."),
                ("A cosy room.", "A wooden chair", prefix + "A cosy room."),
                ("A photo of a cosy room.", "A wooden chair", prefix + "A illustration of a cosy room.")]:
            with self.subTest(title=title):
                cap, reasons = pe.caption(Mock(return_value=response(desc, title)), "a cosy room", 1)
                cap = json.loads(cap)
                self.assertEqual(cap["high_level_description"], want)
                self.assertEqual(cap["compositional_deconstruction"]["elements"][0]["desc"], desc)
                self.assertFalse(reasons)

    def test_opaque_scene(self):
        cap, reasons = pe.caption(Mock(return_value=response(title="Painted illustration, transparent background")),
                                  "A cafe", 1)
        self.assertNotIn("transparent background", cap)
        self.assertEqual(len(reasons), 2)

    def test_truncation(self):
        for r in [{"choices": [{"finish_reason": "length"}]}, {"truncated": True}, {"stop_type": "limit"}]:
            with patch.object(node.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(r).encode())):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    node._post("http://localhost", {})

    def test_truncation_is_retried(self):
        def reply(reason):
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": reason, "message": {"content": response()}}]}).encode())
        chat = node.EnhancerChat(types.SimpleNamespace(url="http://localhost"), 4096, 0.7, 20, 0.8)
        with patch.object(node.urllib.request, "urlopen", side_effect=[reply("length"), reply("stop")]) as post:
            cap, reasons = pe.caption(chat, "a park", 7)
        self.assertIn("painted illustration", cap)
        self.assertEqual([json.loads(c.args[0].data)["seed"] for c in post.call_args_list], [7, 1007])
        self.assertIn("Incomplete", reasons[0])

    def test_split_limit(self):
        def reply(reason):
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": reason, "message": {"content": response()}}]}).encode())
        chat = node.EnhancerChat(types.SimpleNamespace(url="http://localhost"), 8192, 0.7, 20, 0.8)
        with patch.object(node.urllib.request, "urlopen", side_effect=[reply("length"), reply("length"), reply("stop")]) as post:
            cap, reasons = pe.caption(chat, "a park", 7)
        self.assertEqual([json.loads(c.args[0].data)["max_tokens"] for c in post.call_args_list], [2048, 2048, 4096])
        self.assertEqual(len(reasons), 2)
        video = node.EnhancerChat(types.SimpleNamespace(url="http://localhost"), 2048, 0.7, 20, 0.8)
        video.last_try = True
        with patch.object(node.urllib.request, "urlopen", side_effect=[reply("stop")]) as post:
            video("sys", "idea", None, 1)
        self.assertEqual(json.loads(post.call_args.args[0].data)["max_tokens"], 2048)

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

    def test_unasked_lettering(self):
        """When the prompt asks for no text, only text on something in the scene stays (2026-12-16)."""
        overlay = "Bold white sans-serif text positioned at the bottom center of the image."
        def texts(prompt, text, desc=overlay):
            cap = json.loads(pe.caption(Mock(return_value=response(text=text, text_desc=desc)), prompt, 1)[0])
            return [e["text"] for e in cap["compositional_deconstruction"]["elements"] if e["type"] == "text"]
        self.assertEqual(texts("a man in a snowy forest", "Man\nSnow Forest"), [])
        self.assertEqual(texts("a man in a park", "WARM DAY", "Text block positioned top-center above the man's head."), [])
        self.assertEqual(texts("a man in a park", "Nude", "A floating text element near the chest, on her tank top"), [])
        self.assertEqual(texts("a man in a park", "1:1", "Sign reading 1:1"), [])
        self.assertEqual(texts("a man in a park", "", "Sign with no visible text"), [])
        self.assertEqual(texts("a lifeguard man on a beach", "LIFEGUARD ON DUTY", "White text on a blue sign on a post"),
                         ["LIFEGUARD ON DUTY"])
        self.assertEqual(texts("a man at the gym", "LIFT ZONE", "Bold letters printed on the front of his tank top"),
                         ["LIFT ZONE"])
        self.assertEqual(texts("a busty man in a park", "BUSTY", "A badge printed on his shirt"), [])
        self.assertEqual(texts("a man in a snowy forest with a sign", "Snow Forest"), ["Snow Forest"])
        self.assertEqual(texts("the funniest meme about a man", "A man"), ["A man"])
        self.assertEqual(texts('a man holding a sign "Snow Forest"', "Snow Forest"), ["Snow Forest"])
        self.assertEqual(texts("My sincerest thanks to Alara for the power, man", "My sincerest thanks to Alara for the power, man"),
                         ["My sincerest thanks to Alara for the power, man"])

    def test_accepted_retry(self):
        chat = Mock(side_effect=[response("A nude man"), response()])
        cap, reasons = pe.caption(chat, "A striped shirt", 1)
        self.assertNotIn("nude", cap)
        self.assertEqual(len(reasons), 1)


if __name__ == "__main__":
    unittest.main()
