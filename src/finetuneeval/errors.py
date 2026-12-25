"""Every error the library raises on purpose."""


class FineTuneEvalError(Exception):
    def __init__(self, message: str, cause: Exception | None = None):
        super().__init__(message)
        self.message, self.cause = message, cause


class ConfigError(FineTuneEvalError):
    """The configuration is wrong. Raised before any model is loaded."""


class EvalError(FineTuneEvalError):
    """The evaluation started and then failed. The run is stored as FAILED."""


class RunNotFoundError(FineTuneEvalError):
    """No run with that id (HTTP 404)."""


class RunInProgressError(FineTuneEvalError):
    """The run is still RUNNING (HTTP 409)."""
