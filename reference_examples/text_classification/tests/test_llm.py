import os
import unittest
from unittest import mock

from text_classification.llm import LLM, provider_route


class ProviderRouteTests(unittest.TestCase):
    def test_hosted_names_pass_through_and_openai_prefix_is_dropped(self):
        self.assertEqual(
            provider_route("gemini/gemini-3.5-flash-lite"),
            "gemini/gemini-3.5-flash-lite",
        )
        self.assertEqual(provider_route("openai/gpt-6-luna"), "gpt-6-luna")

    def test_custom_endpoint_uses_the_local_route(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            self.assertEqual(
                provider_route("gpt-oss-120b", "http://host:8000/v1"),
                "local/gpt-oss-120b",
            )
            self.assertEqual(os.environ["LOCAL_BASE_URL"], "http://host:8000/v1")


class SamplingSettingsTests(unittest.TestCase):
    def test_default_temperature_only_models_send_no_temperature(self):
        self.assertIsNone(LLM(model="gpt-6-luna", temperature=0.0).temperature)
        self.assertEqual(
            LLM(model="gemini/gemini-3.5-flash-lite", temperature=0.0).temperature, 0.0
        )

    def test_local_server_gets_an_explicit_token_limit(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            self.assertEqual(
                LLM(model="gpt-oss-120b", api_base="http://host:8000/v1").max_tokens,
                16384,
            )
        self.assertIsNone(LLM(model="gemini/gemini-3.5-flash-lite").max_tokens)


if __name__ == "__main__":
    unittest.main()
