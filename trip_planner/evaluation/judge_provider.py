"""Provider-native structured response, evaluation only.

No Crew, no tools or application retry. The existing production LLM factory is
unchanged. Adapters extract only usage and response text; never log payloads.
"""
from trip_planner.evaluation.judge import JudgeProviderError, judgement_schema


class StructuredJudgeLLM:
    def __init__(self, provider, model, api_key, *, timeout=60, max_tokens=4096,
                 client=None):
        if provider not in {"openai", "gemini"}:
            raise ValueError("unsupported_judge_provider")
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.usage = {}
        if client is not None:
            self.client = client
        elif provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        else:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout*1000)))

    def call(self, *, messages):
        self.usage = {}
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0,
                max_completion_tokens=self.max_tokens, store=False,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "travel_answer_judgement", "strict": True,
                    "schema": judgement_schema()}})
            usage = response.usage
            if usage is not None:
                self.usage = {"prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens, "successful_requests": 1}
                details = getattr(usage, "prompt_tokens_details", None)
                completion = getattr(usage, "completion_tokens_details", None)
                self.usage["cached_prompt_tokens"] = getattr(details, "cached_tokens", 0) or 0
                self.usage["reasoning_tokens"] = getattr(completion, "reasoning_tokens", 0) or 0
            if not response.choices:
                raise JudgeProviderError("no_choice")
            choice = response.choices[0]
            if getattr(choice.message, "refusal", None):
                raise JudgeProviderError("model_refusal")
            if choice.finish_reason != "stop":
                raise JudgeProviderError("incomplete_generation")
            return choice.message.content
        # Gemini native schema uses the same field/enum contract; the local
        # parser additionally rejects unknown fields and duplicate indexes.
        response = self.client.models.generate_content(
            model=self.model, contents=messages[1]["content"],
            config={"system_instruction": messages[0]["content"],
                    "temperature": 0, "max_output_tokens": self.max_tokens,
                    "response_mime_type": "application/json",
                    "response_schema": judgement_schema(gemini=True)})
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            self.usage = {"prompt_tokens": getattr(usage,"prompt_token_count",0) or 0,
                          "completion_tokens": getattr(usage,"candidates_token_count",0) or 0,
                          "total_tokens": getattr(usage,"total_token_count",0) or 0,
                          "reasoning_tokens": getattr(usage,"thoughts_token_count",0) or 0,
                          "cached_prompt_tokens": getattr(usage,"cached_content_token_count",0) or 0,
                          "successful_requests": 1}
        candidates = getattr(response, "candidates", None)
        if not candidates:
            raise JudgeProviderError("no_choice")
        finish = getattr(candidates[0], "finish_reason", None)
        if str(getattr(finish, "value", finish)) != "STOP":
            raise JudgeProviderError("incomplete_generation")
        return response.text

    def get_token_usage_summary(self):
        return dict(self.usage)


def build_judge_llm(settings, provider, model):
    return StructuredJudgeLLM(provider, model, settings.get_api_key(provider),
                              timeout=settings.llm_timeout)