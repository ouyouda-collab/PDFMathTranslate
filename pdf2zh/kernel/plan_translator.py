"""Install subscription translation in the isolated precise worker and its children."""
import json
import os
import sys

from pdf2zh_next import high_level
from pdf2zh_next.translator import get_rate_limiter
from pdf2zh_next.translator.base_translator import BaseTranslator

from pdf2zh.chatgpt_plan import request


class PlanTranslator(BaseTranslator):
    name = "chatgpt-plan"

    def __init__(self, settings, rate_limiter):
        super().__init__(settings, rate_limiter)
        self.model = os.environ["PDF2ZH_PLAN_TRANSLATION_MODEL"]
        self.add_cache_impact_parameters("model", self.model)

    def send(self, messages):
        try:
            return request("translate", model=self.model, input=messages).strip()
        except ValueError as error:
            print(json.dumps({"type": "error", "fatal": True, "message": str(error),
                              "status_code": getattr(error, "status_code", None)}),
                  file=sys.stderr, flush=True)
            raise

    def do_translate(self, text, rate_limit_params=None):
        return self.send(self.prompt(text))

    def do_llm_translate(self, text, rate_limit_params=None):
        return None if text is None else self.send([{"role": "user", "content": text}])


def install():
    high_level.get_translator = lambda settings: PlanTranslator(
        settings, get_rate_limiter(settings.translation.qps))
    high_level.get_term_translator = lambda settings: PlanTranslator(
        settings, get_rate_limiter(settings.translation.term_qps or settings.translation.qps))
