"""Exception types shared across the package."""


class LLMEvalError(Exception):
    """Base class for errors raised by llm-eval."""


class SuiteError(LLMEvalError):
    """A suite file is invalid (bad YAML, unknown scorer, missing template variable...)."""


class ProviderError(LLMEvalError):
    """A model provider failed to produce a completion."""


class NotFoundError(LLMEvalError):
    """A run or suite does not exist."""
