# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Custom error class for KISS framework exceptions."""


class KISSError(ValueError):
    """Custom exception class for KISS framework errors."""

    def __init__(self, message: str, code: int | None = None) -> None:
        """Initializes a new instance of the KISSError class.

        Args:
            message: The error message.
            code: The error code.
        """
        super().__init__(message)
        self.code = code

    def __str__(self) -> str:
        if self.code is not None:
            return f"KISS Error (Code: {self.code}): {super().__str__()}"
        return f"KISS Error: {super().__str__()}"


class BudgetExceededError(KISSError):
    """Raised when an agent reaches or exceeds its configured budget.

    A distinct type lets orchestrators stop immediately without invoking
    recovery LLMs (for example ``RelentlessAgent``'s trajectory summarizer),
    which would otherwise spend still more money after the hard limit.
    """


class ModelRefusalError(KISSError):
    """Raised when a model refuses to answer for safety reasons.

    Anthropic adaptive-thinking models (e.g. ``claude-fable-5``) can return
    ``stop_reason="refusal"`` with an EMPTY ``content`` list when their
    safety layer declines a request (observed in production on benign
    security-research prompts).  Retrying the identical request is useless —
    the refusal is deterministic for the same content — so the adapter
    raises this error instead of silently returning an empty turn, and
    ``KISSAgent._run_agentic_loop`` immediately switches to the registered
    fallback model (see ``MODEL_INFO.json``) when one exists.
    """


class ModelOutputTruncatedError(KISSError):
    """Raised when the provider cut a response off at the output-token cap.

    The Responses API terminates such a response with
    ``incomplete_details.reason == "max_output_tokens"``.  The partial
    ``output`` must never be used — a half-formed
    ``function_call.arguments`` string is unparseable — but unlike a
    refusal the request is not deterministically doomed: the same step
    succeeds once the model emits less in a single turn, since reasoning
    tokens count against the same cap.  A distinct type therefore lets
    ``KISSAgent._run_agentic_loop`` retry the step while instructing the
    model to make smaller, append-style edits, instead of aborting the
    whole run.
    """
