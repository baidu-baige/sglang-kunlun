# Copyright 2026 Baidu, Inc.
# Licensed under the Apache License, Version 2.0.
"""The opting-in template and the parser must agree on explicit no-think."""
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
HOOK = runpy.run_path(str(ROOT / "sglang_kunlun/bootstrap/glm53_reasoning.py"))
TEMPLATE = (ROOT / "examples/chat_template/glm53-chat-template-nothink.jinja").read_text()


class TestGlm53TemplateReasoning(unittest.TestCase):
    def test_render_and_parser_agree(self):
        template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        ).from_string(TEMPLATE)
        chat = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_moe_dsa")),
                tokenizer=SimpleNamespace(chat_template=TEMPLATE),
            ),
            reasoning_parser="glm45",
        )
        decide = HOOK["_chat_reasoning_mode"](lambda self, request: True)
        cases = [
            ({}, {}, None, True),
            ({"thinking": True, "enable_thinking": True}, {}, "low", True),
            ({"thinking": False}, {}, None, False),
            ({"enable_thinking": False}, {}, None, False),
            ({}, {}, "none", False),
            ({"reasoning_effort": "none"}, {}, None, False),
            ({"thinking": False, "enable_thinking": True}, {}, "high", False),
            ({"thinking": True}, {"thinking": False}, None, True),
            ({}, {"enable_thinking": False}, None, False),
            ({"thinking": 0}, {}, None, True),
        ]
        for kwargs, defaults, effort, expected in cases:
            with self.subTest(kwargs=kwargs, defaults=defaults, effort=effort):
                chat.default_chat_template_kwargs = defaults
                request = SimpleNamespace(chat_template_kwargs=kwargs, reasoning_effort=effort)
                rendered = template.render(
                    messages=[{"role": "user", "content": "2+3?"}],
                    add_generation_prompt=True,
                    **{"reasoning_effort": effort, **defaults, **kwargs},
                )
                self.assertTrue(rendered.endswith("<think>" if expected else "<think></think>"))
                self.assertIs(decide(chat, request), expected)

    def test_legacy_template_and_other_models_delegate(self):
        decide = HOOK["_chat_reasoning_mode"](lambda self, request: "original")
        req = SimpleNamespace(chat_template_kwargs={"enable_thinking": False}, reasoning_effort=None)
        for model, parser, template in [
            ("glm_moe_dsa", "glm45", "legacy template"),
            ("glm_moe_dsa", "other", TEMPLATE),
            ("other_model", "glm45", TEMPLATE),
        ]:
            chat = SimpleNamespace(
                reasoning_parser=parser,
                tokenizer_manager=SimpleNamespace(
                    model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model)),
                    tokenizer=SimpleNamespace(chat_template=template),
                ),
            )
            with self.subTest(model=model, parser=parser):
                self.assertEqual(decide(chat, req), "original")
