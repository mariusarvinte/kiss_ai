# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Core KISS agent implementation with native function calling support."""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from kiss.core.base import Base
from kiss.core.kiss_error import (
    BudgetExceededError,
    KISSError,
    ModelOutputTruncatedError,
    ModelRefusalError,
)
from kiss.core.models.model import Attachment
from kiss.core.models.model_info import (
    calculate_cost,
    get_long_context_pricing,
    get_max_context_length,
    get_model_pricing,
    model,
)
from kiss.core.utils import substitute_prompt_args

logger = logging.getLogger(__name__)

_NON_RETRYABLE_ERROR_TYPES = (
    "AuthenticationError",
    "PermissionDeniedError",
    "PermissionDenied",
)
_NON_RETRYABLE_PHRASES = (
    "api key",
    "api_key",
    "invalid key",
    "invalid x-api-key",
    "incorrect api key",
    "unauthorized",
    "permission denied",
    "could not resolve authentication",
    # Fable-5 production failures: the model has been deprecated / gated
    # by Anthropic ("Claude Fable 5 is not available. Please use Opus
    # 4.8"), and account-level credit-balance-too-low errors surface as
    # 400s.  Both keep 3× retries burning quota with identical failures;
    # marking them non-retryable lets the fallback path (registered in
    # MODEL_INFO.json via the ``fallback`` field, resolved via
    # ``get_fallback_model``) take over immediately.
    "is not available",
    "not_found_error",
    "credit balance is too low",
)
MAX_CONSECUTIVE_ERRORS = 3
MAX_CONSECUTIVE_NO_TOOL_CALLS = 2
#: A run may only finish once this percentage of its step budget has been used.
FINISH_STEP_THRESHOLD_PERCENT = 90

#: Appended to the model's usage line once a run is nearly out of steps,
#: after a generic "N steps left" prefix.  Domain-specific advice belongs
#: in the consumer's override (``KISSAgent.wrapup_notice``); the default
#: only covers what is true of any agent hitting its step limit.
DEFAULT_WRAPUP_NOTICE = (
    "Stop starting new work and consolidate what you already have: finish "
    "anything you left half-done, then return your final answer. Running out "
    "of steps is not a reason to lower your standards, weaken a check, or "
    "leave something broken behind."
)
#: How many times a run may recover from a provider-side output-token
#: cut-off before giving up.  Kept low: if shrinking the turn twice does
#: not help, the step is genuinely too large for the model's cap.
MAX_TRUNCATED_RESPONSES = 2

#: Injected after a :class:`ModelOutputTruncatedError` so the retried step
#: produces a smaller turn.  Reasoning tokens count against the same cap,
#: so the message targets deliberation as well as tool payloads.
OUTPUT_TRUNCATED_RETRY_MSG = (
    "**The provider killed your last response: you tried to generate so much "
    "output in one turn that you hit the hard output limit. Everything you "
    "produced was discarded, so that step cost budget and achieved nothing.**\n"
    "\n"
    "Retry the same step, but keep the turn small:\n"
    "- Reason briefly, then act. Long deliberation counts against the same limit.\n"
    "- Do not rewrite a whole file. Writing a file you already have forces you to "
    "regenerate everything in it, and a truncated write destroys it.\n"
    "- Append to existing files instead, e.g. a shell heredoc "
    "(`cat >> <file> << 'EOF'` ... `EOF`), adding one small piece at a time.\n"
    "- Prefer a surgical edit with the smallest old/new text that does the job.\n"
    "- Make one small tool call, and never echo file contents back to yourself.\n"
)


class _EmptyModelResponseError(KISSError):
    """Raised when a model repeatedly returns no text and no tool calls.

    This is a recoverable model/adapter failure when the active model has a
    registered fallback: unlike normal prompt/validation ``KISSError``s, the
    agent loop can swap to the fallback model and continue the same task.
    """


def _call_args(function_call: dict[str, Any]) -> dict[str, Any]:
    """Return the arguments dict of a function call, or {} if absent/malformed."""
    raw_args = function_call.get("arguments")
    return raw_args if isinstance(raw_args, dict) else {}


def _is_retryable_error(e: Exception) -> bool:
    error_type = type(e).__name__
    if any(pattern in error_type for pattern in _NON_RETRYABLE_ERROR_TYPES):
        return False
    error_msg = str(e).lower()
    if any(phrase in error_msg for phrase in _NON_RETRYABLE_PHRASES):
        return False
    return True


if TYPE_CHECKING:  # pragma: no cover
    from kiss.core.printer import Printer


def _format_price(price: float) -> str:
    """Format a price without rounding a real digit away."""
    text = f"{price:.2f}"
    if float(text) != price:
        text = f"{price:.10g}"
    return f"${text}"


class KISSAgent(Base):
    """A KISS agent using native function calling."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        # Optional hook invoked at the top of every ``_execute_step``,
        # immediately before the next model call.  Receives the live
        # :class:`kiss.core.models.model.Model` so the hook can mutate
        # its conversation (e.g. ``add_message_to_conversation``) to
        # inject additional user-role context queued asynchronously by
        # an external source (e.g. the VS Code frontend's
        # ``appendUserMessage`` command — see
        # :meth:`kiss.agents.sorcar.sorcar_agent.SorcarAgent.run`).
        self.pre_step_hook: Callable[..., None] | None = None
        # Optional hook invoked by :meth:`_check_limits` after this
        # agent's own budget/step checks.  Installed by
        # :class:`kiss.core.relentless_agent.RelentlessAgent` on each
        # per-session executor so the executor also enforces the
        # PARENT task's total budget — including spend attributed to
        # the parent mid-session by parallel sub-agents (see
        # ``_attribute_sub_usage`` in ``sorcar_agent``), which this
        # executor's own ``budget_used`` never sees.  The hook raises
        # :class:`KISSError` when the parent's budget is exceeded.
        self.budget_check_hook: Callable[[], None] | None = None
        # Number of remaining steps at which the model starts being told
        # to wrap up.  0 disables the notice entirely.
        self.wrapup_steps: int = 0
        # Advice delivered with that notice.  Consumers override this to
        # say what "wrapping up" means for their task.
        self.wrapup_notice: str = DEFAULT_WRAPUP_NOTICE

    def _reset(
        self,
        model_name: str,
        is_agentic: bool,
        max_steps: int | None,
        max_budget: float | None,
        model_config: dict[str, Any] | None,
        printer: Printer | None = None,
        verbose: bool | None = None,
        print_prompts: bool = True,
    ) -> None:
        self.model_name = model_name
        # When False, the system prompt and task prompt are NOT printed
        # to the printer.  Internal helper agents (e.g. the summarizer in
        # ``RelentlessAgent``) share the parent task's printer; printing
        # their internal prompts would surface confusing
        # ``type="prompt"`` events in the user-visible event stream.
        self.print_prompts = print_prompts
        self.verbose = verbose if verbose is not None else True
        self.set_printer(printer, verbose=self.verbose)
        token_callback = self.printer.token_callback if self.printer else None
        thinking_callback = self.printer.thinking_callback if self.printer else None

        existing = getattr(self, "model", None)
        if (  # pragma: no branch
            existing is not None
            and existing.model_name == self.model_name
            and existing.model_config == (model_config or {})
        ):
            existing.reset_conversation()
            existing.token_callback = token_callback
            existing.thinking_callback = thinking_callback
            self.model = existing
        else:
            self.model = model(
                model_name,
                model_config=model_config,
                token_callback=token_callback,
                thinking_callback=thinking_callback,
            )
        self.is_agentic = is_agentic
        self.max_steps = max_steps if max_steps is not None else 100
        self.max_budget = max_budget if max_budget is not None else 10.0
        self.function_map: dict[str, Callable[..., Any]] = {}
        self._cached_tools_schema: list[dict[str, Any]] | None = None
        self.messages: list[dict[str, Any]] = []
        self.step_count = 0
        self.total_tokens_used = 0
        self.budget_used = 0.0
        self.run_start_timestamp = int(time.time())
        self._consecutive_no_tool_calls = 0
        self._truncated_responses = 0
        # Saved so ``_try_switch_to_fallback`` can rebuild the model
        # (preserving ``base_url``/``api_key`` overrides) when a
        # non-retryable model error triggers a fallback swap.
        self._model_config: dict[str, Any] | None = model_config
        # One-shot guard: only allow one fallback swap per run, so that
        # a misconfigured ``fallback: A`` chain (A→B→A, or A→A) cannot
        # spin infinitely.
        self._fallback_used = False
        self._report_model_pricing()

    def _set_prompt(
        self,
        prompt_template: str,
        arguments: dict[str, str] | None = None,
        attachments: list[Attachment] | None = None,
    ) -> None:
        """Sets the prompt for the agent.

        Args:
            prompt_template: The template string for the prompt with placeholders.
            arguments: Optional dictionary of arguments to substitute into the template.
            attachments: Optional list of file attachments (images, PDFs) to include.
        """
        assert self.model is not None
        self.arguments = dict(arguments) if arguments is not None else {}
        self.prompt_template = prompt_template
        full_prompt = substitute_prompt_args(self.prompt_template, self.arguments)

        self._add_message("user", full_prompt)
        self.model.initialize(full_prompt, attachments=attachments)
        if self.printer and self.print_prompts:
            self.printer.print(full_prompt, type="prompt")

    def run(
        self,
        model_name: str,
        prompt_template: str,
        arguments: dict[str, str] | None = None,
        system_prompt: str = "",
        tools: list[Callable[..., Any]] | None = None,
        is_agentic: bool = True,
        max_steps: int | None = None,
        max_budget: float | None = None,
        model_config: dict[str, Any] | None = None,
        printer: Printer | None = None,
        verbose: bool | None = None,
        attachments: list[Attachment] | None = None,
        print_prompts: bool = True,
    ) -> str:
        """
        Runs the agent's main ReAct loop to solve the task.

        Args:
            model_name (str): The name of the model to use for the agent.
            prompt_template (str): The prompt template for the agent.
            arguments (dict[str, str] | None): The arguments to be substituted into the prompt
                template. Default is None.
            system_prompt (str): Optional system prompt to provide to the model.
                Default is empty string (no system prompt).
            tools (list[Callable[..., Any]] | None): The tools to use for the agent.
                If None, no tools are provided (only the built-in finish tool is added).
            is_agentic (bool): Whether the agent is agentic. Default is True.
            max_steps (int): The maximum number of steps to take.
                Default is 100.
            max_budget (float): The maximum budget to spend.
                Default is 10.0.
            model_config (dict[str, Any] | None): The model configuration to use for the agent.
                Default is None.
            printer (Printer | None): Optional printer for streaming output.
                Default is None.
            verbose (bool | None): Whether to print output to console.
                Default is None (verbose enabled).
            attachments (list[Attachment] | None): Optional file attachments (images, PDFs)
                to include in the initial prompt. Default is None.
            print_prompts (bool): Whether to print the system prompt and task
                prompt to the printer. Internal helper agents (e.g. the
                summarizer in RelentlessAgent) pass False so their internal
                prompts never surface as user-visible "prompt" events in a
                shared printer's event stream. Default is True.

        Returns:
            str: The result of the agent's task.
        """
        try:
            if system_prompt:
                model_config = dict(model_config) if model_config else {}
                model_config.setdefault("system_instruction", system_prompt)
            self._reset(
                model_name,
                is_agentic,
                max_steps,
                max_budget,
                model_config,
                printer,
                verbose,
                print_prompts=print_prompts,
            )

            if not self.is_agentic and tools is not None:
                raise KISSError(
                    f"Tools cannot be provided for a non-agentic agent "
                    f"{self.name} with id {self.id}."
                )
            self._setup_tools(tools)
            if system_prompt and self.printer and self.print_prompts:
                self.printer.print(system_prompt, type="system_prompt")
            self._set_prompt(prompt_template, arguments, attachments=attachments)

            if not self.is_agentic:
                return self._run_non_agentic()

            return self._run_agentic_loop()

        finally:
            self._save()

    def _setup_tools(self, tools: list[Callable[..., Any]] | None) -> None:
        """Setup tools for agentic mode.

        Adds finish tool if not present, and web tools if enabled in config.
        Pre-builds and caches the tool schema so it is not rebuilt on every LLM call.

        Args:
            tools: Optional list of callable tools to make available to the agent.
        """
        if not self.is_agentic:
            return

        tools = tools or []
        tool_names = {getattr(tool, "__name__", None) for tool in tools}

        if "finish" not in tool_names:
            tools.append(self.finish)

        self._add_functions(tools)
        self._cached_tools_schema = self._build_tools_schema()

    def _build_tools_schema(self) -> list[dict[str, Any]]:
        """Build the tool schema, including the run-specific finish threshold."""
        tools_schema = self.model._build_openai_tools_schema(self.function_map)
        for tool_schema in tools_schema:
            function_schema = tool_schema.get("function", {})
            if function_schema.get("name") == "finish":
                function_schema["description"] = self._finish_tool_description()
        return tools_schema

    def _run_non_agentic(self) -> str:
        """Run a single generation without tools.

        Returns:
            str: The generated response text from the model.
        """
        start_timestamp = int(time.time())
        self.step_count = 1

        response_text, response = self.model.generate()
        self._update_tokens_and_budget_from_response(response)
        usage_info_str = self._get_usage_info_string()
        self._add_message(
            "model",
            response_text + "\n```text\n" + usage_info_str + "\n```\n",
            start_timestamp,
        )
        if response_text and self.printer:
            self.printer.print(
                response_text,
                type="result",
                step_count=self.step_count,
                total_tokens=self.total_tokens_used,
                cost=f"${self.budget_used:.4f}",
            )
        return str(response_text)

    def _try_switch_to_fallback(
        self, reason: str = "a non-retryable error"
    ) -> str | None:
        """Swap ``self.model`` to the registered fallback model, if any.

        Consulted by :meth:`_run_agentic_loop` after a recoverable
        model-level failure: a non-retryable provider error (model gated /
        deprecated, credit balance too low, etc.) or repeated empty turns
        from a provider adapter.  If ``MODEL_INFO`` registers a ``fallback``
        for the current model name, this method:

        1. Guards against repeated swaps within a single run (only one
           fallback is allowed per :meth:`run` invocation).
        1. Rebuilds the model via :func:`kiss.core.models.model_info.model`
           using the same ``model_config`` originally passed to
           :meth:`run` (preserving ``base_url``/``api_key`` overrides
           used by end-to-end tests) and the printer's streaming
           callbacks.
        1. Copies the primary model's conversation history onto the
           new model so no context is lost.
        1. Rebuilds :attr:`_cached_tools_schema` so
           :meth:`_execute_step` calls the fallback provider's schema
           (Anthropic-vs-OpenAI-vs-Gemini all differ).
        1. Emits a visible ``system_prompt`` event announcing the swap.

        Returns:
            The new model name on a successful swap, or ``None`` when no
            fallback is registered, the fallback equals the current
            model, or the one-shot guard has already been consumed.
        """
        from kiss.core.models.model_info import get_fallback_model

        if self._fallback_used:
            return None
        new_name = get_fallback_model(self.model_name)
        if not new_name or new_name == self.model_name:
            return None
        old_conversation = list(self.model.conversation)
        token_cb = self.printer.token_callback if self.printer else None
        thinking_cb = self.printer.thinking_callback if self.printer else None
        new_model = model(
            new_name,
            model_config=self._model_config,
            token_callback=token_cb,
            thinking_callback=thinking_cb,
        )
        # ``initialize`` performs the SDK client construction (an
        # OpenAI/Anthropic/... constructor call) — without it,
        # ``generate_and_process_with_tools`` would dereference
        # ``self.client`` which is ``None`` after ``__init__``.  We pass
        # an empty prompt because we immediately overwrite the
        # conversation with the primary model's history below, so the
        # value ``initialize`` seeds is irrelevant.
        new_model.initialize("")
        new_model.conversation = old_conversation
        new_model.usage_info_for_messages = self.model.usage_info_for_messages
        self.model = new_model
        old_name = self.model_name
        self.model_name = new_name
        self._cached_tools_schema = self._build_tools_schema()
        self._fallback_used = True
        if self.printer:
            self.printer.print(
                f"Model {old_name} returned {reason}; "
                f"switching to fallback model: {new_name}",
                type="system_prompt",
            )
        # The fallback bills differently, and the run keeps spending
        # against the same budget.
        self._report_model_pricing()
        return new_name

    def _run_agentic_loop(self) -> str:
        consecutive_errors = 0
        for _ in range(self.max_steps):
            self.step_count += 1
            self._check_limits()
            try:
                result = self._execute_step()
                consecutive_errors = 0
                if result is not None:
                    if self.printer:
                        cost = f"${self.budget_used:.4f}"
                        self.printer.print(
                            result,
                            type="result",
                            step_count=self.step_count,
                            total_tokens=self.total_tokens_used,
                            cost=cost,
                        )
                    return result
            except KISSError as e:  # pragma: no cover – requires model to fail mid-step
                logger.debug("Exception caught", exc_info=True)
                if isinstance(e, ModelOutputTruncatedError):
                    # The provider stopped generating at the output-token
                    # cap, so the partial turn was discarded.  The step
                    # itself is fine — retry it asking for less output.
                    self._truncated_responses += 1
                    if self._truncated_responses <= MAX_TRUNCATED_RESPONSES:
                        logger.warning(
                            "Response truncated by the provider (%s); retry %d/%d.",
                            e,
                            self._truncated_responses,
                            MAX_TRUNCATED_RESPONSES,
                        )
                        self._add_message("user", OUTPUT_TRUNCATED_RETRY_MSG)
                        self.model.add_message_to_conversation(
                            "user", OUTPUT_TRUNCATED_RETRY_MSG
                        )
                        consecutive_errors = 0
                        continue
                    raise
                if isinstance(e, _EmptyModelResponseError | ModelRefusalError):
                    # ModelRefusalError: the provider's safety layer refused
                    # the request (stop_reason="refusal", empty content —
                    # fable-5 does this on benign security-research prompts
                    # that opus-4-8 answers normally).  A refusal is
                    # deterministic for identical content, so retrying is
                    # pointless — swap to the fallback model immediately.
                    reason = (
                        'a safety refusal (stop_reason="refusal")'
                        if isinstance(e, ModelRefusalError)
                        else "repeated empty responses"
                    )
                    new_name = self._try_switch_to_fallback(reason=reason)
                    if new_name is not None:
                        consecutive_errors = 0
                        self._consecutive_no_tool_calls = 0
                        continue
                raise
            except Exception as e:
                logger.debug("Exception caught", exc_info=True)
                if not _is_retryable_error(e):
                    new_name = self._try_switch_to_fallback(
                        reason="a non-retryable error"
                    )
                    if new_name is None:
                        raise KISSError(f"Non-retryable error from model: {e}") from e
                    consecutive_errors = 0
                    self._consecutive_no_tool_calls = 0
                    continue
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    raise KISSError(
                        f"Agent {self.name} failed with {consecutive_errors} "
                        f"consecutive errors. Last error: {e}"
                    ) from e
                content = (
                    f"Failed to get response from Model: {e}.\nPlease try again.\n"
                )
                self.model.add_message_to_conversation("user", content)
                self._add_message("user", content)

        raise KISSError(  # pragma: no cover
            f"Agent {self.name} completed {self.max_steps} steps without finishing."
        )

    def _execute_step(self) -> str | None:
        """Execute a single step in the ReAct loop.

        Returns:
            str | None: The result string if the task is finished, None otherwise.
        """
        start_timestamp = int(time.time())
        logger.info(
            "Step %d/%d start: agent=%s budget=$%.4f/%s tokens=%d",
            self.step_count,
            self.max_steps,
            self.name,
            self.budget_used,
            f"${self.max_budget:.2f}",
            self.total_tokens_used,
        )

        if self.pre_step_hook is not None:
            self.pre_step_hook(self.model)
        function_calls, response_text, response = (
            self.model.generate_and_process_with_tools(
                self.function_map, tools_schema=self._cached_tools_schema
            )
        )
        self._update_tokens_and_budget_from_response(response)
        usage_info = self._get_usage_info_string()
        # The wrap-up advice goes to the model only: it would swamp the
        # printer's one-line usage readout.
        self.model.set_usage_info_for_messages(usage_info + self._get_wrapup_notice())
        if self.printer:
            self.printer.print(
                usage_info,
                type="usage_info",
                total_tokens=self.total_tokens_used,
                cost=f"${self.budget_used:.4f}",
                total_steps=self.step_count,
            )

        # Enforce the budget on the very response that exceeded it:
        # without this, an over-budget response would still execute a
        # full round of (potentially very expensive) tool calls and only
        # stop at the top of the NEXT step. When the response contains
        # ONLY currently permitted ``finish`` calls, the agent is already
        # stopping — let it through so the final result is returned instead
        # of discarded. A premature ``finish`` remains subject to the check.
        # A mixed finish + non-finish response is still checked, so the
        # finish call cannot become a loophole for extra tool execution.
        if function_calls and any(
            fc["name"] != "finish" or not self._can_finish() for fc in function_calls
        ):
            self._check_limits()

        if not function_calls:
            self._consecutive_no_tool_calls += 1
            self._add_message(
                "model",
                response_text + "\n```text\n" + usage_info + "\n```\n",
                start_timestamp,
            )
            if self._consecutive_no_tool_calls >= MAX_CONSECUTIVE_NO_TOOL_CALLS:
                # When the model returns text content but no tool calls,
                # treat it as an implicit finish (covered by
                # test_no_tool_call_loop.py).  But if the response is
                # empty/whitespace-only, returning it would surface to the
                # user as the literal string "(no result)" (substituted by
                # JsonPrinter._broadcast_result) and be persisted as
                # "No summary available" — a silent task death.  This was
                # the production failure mode for claude-fable-5 (task
                # history ids 3706/3707/3708/3710 in ~/.kiss/sorcar.db),
                # where the provider adapter dropped reasoning blocks and
                # left an empty assistant turn.  Raise a visible diagnostic
                # so RelentlessAgent can route it into a success=False
                # result the user can act on.
                if not response_text or not response_text.strip():
                    raise _EmptyModelResponseError(
                        f"Agent {self.name} aborted: model "
                        f"{self.model_name} returned "
                        f"{self._consecutive_no_tool_calls} consecutive "
                        f"empty responses (no text and no tool calls) at "
                        f"step {self.step_count}. This often indicates a "
                        f"streaming or reasoning-block parsing issue in "
                        f"the model adapter. Try a different model or "
                        f"restart the task."
                    )
                return str(response_text)
            retry_msg = (
                "**Your response MUST have at least one function call. "
                "Your response has 0 function calls.**"
            )
            self._add_message("user", retry_msg)
            self.model.add_message_to_conversation("user", retry_msg)
            return None

        self._consecutive_no_tool_calls = 0
        call_reprs = []
        function_results: list[tuple[str, dict[str, Any]]] = []
        finish_result: str | None = None

        for fc in function_calls:
            name, response_str = self._execute_tool(fc)
            args_str = ", ".join(f"{k}={v!r}" for k, v in _call_args(fc).items())
            call_reprs.append(f"```python\n{name}({args_str})\n```")
            function_results.append((name, {"result": response_str}))
            if name == "finish" and self._can_finish():
                finish_result = response_str
            else:
                # A tool such as ``run_parallel`` can attribute a large
                # amount of sub-agent spend to the relentless parent.
                # Re-check immediately after EVERY non-terminal tool result
                # so a later tool from this same response cannot run after
                # the parent budget has already been exhausted.
                self._check_limits()

        model_content = (
            response_text
            + "\n"
            + "\n".join(call_reprs)
            + "\n```text\n"
            + usage_info
            + "\n```\n"
        )
        tool_call_timestamp = int(time.time())
        self._add_message("model", model_content, start_timestamp)
        self._add_message(
            "user",
            "\n\n".join(
                f"[{name}]: {result['result']}" for name, result in function_results
            ),
            tool_call_timestamp,
        )

        if finish_result is not None:
            logger.info(
                "finish() called: agent=%s step=%d budget=$%.4f tokens=%d result=%r",
                self.name,
                self.step_count,
                self.budget_used,
                self.total_tokens_used,
                finish_result[:200] if len(finish_result) > 200 else finish_result,
            )
            return finish_result

        self.model.add_function_results_to_conversation_and_return(function_results)
        return None

    def _execute_tool(
        self,
        function_call: dict[str, Any],
    ) -> tuple[str, str]:
        """Execute a single tool call.

        Returns:
            tuple[str, str]: (function_name, function_response_string).
        """
        function_name = function_call["name"]
        function_args = _call_args(function_call)

        if self.printer:
            self.printer.print(
                function_name, type="tool_call", tool_input=function_args
            )

        is_error = False
        try:
            if function_name == "finish" and not self._can_finish():
                function_response = self._finish_unavailable_message()
            elif function_name not in self.function_map:  # pragma: no cover
                raise KISSError(f"Function {function_name} is not a registered tool")
            else:
                function_response = str(
                    self.function_map[function_name](**function_args)
                )
        except BudgetExceededError:
            # Budget exhaustion is a hard stop, not a recoverable tool
            # failure.  Propagate it instead of converting it into text
            # that would let the agent continue spending.
            raise
        except (Exception, SystemExit) as e:
            logger.debug("Exception caught", exc_info=True)
            fn = self.function_map.get(function_name)
            sig = inspect.signature(fn) if fn else None
            sig_str = f"\nExpected signature: {function_name}{sig}" if sig else ""
            function_response = (
                f"Failed to call {function_name} with {function_args}: {e}{sig_str}\n"
            )
            # The tool invocation itself raised — mark the printed
            # ``tool_result`` as an error so the terminal surfaces the
            # red ``FAILED`` rule (and so the Read-specific
            # syntax-highlighting branch in ``ConsolePrinter`` cannot
            # misrender the "Failed to call …" diagnostic as Python
            # source).  Note: in-tool sentinels like "Error:" or
            # "(file is empty)" do NOT set this flag — those are
            # valid (non-raised) tool return values and are filtered
            # by the printer's own content-based guard.
            is_error = True

        if self.printer:
            self.printer.print(
                function_response,
                type="tool_result",
                tool_name=function_name,
                tool_input=function_args,
                is_error=is_error,
            )

        return function_name, function_response

    def _check_limits(self) -> None:
        """Check budget and step limits, raise KISSError if exceeded.

        Raises:
            KISSError: If agent budget or step limit is exceeded.
        """
        # A budget is a hard cap.  At exact equality there is no money
        # left for another provider request, so stop before starting one
        # (this also makes a configured $0 budget issue zero requests).
        if self.budget_used >= self.max_budget:
            raise BudgetExceededError(f"Agent {self.name} budget exceeded.")
        if self.step_count > self.max_steps:
            raise KISSError(f"Agent {self.name} exceeded {self.max_steps} steps.")
        if self.budget_check_hook is not None:
            self.budget_check_hook()

    def _add_functions(self, tools: list[Callable[..., Any]]) -> None:
        """Adds callable tools to the agent's function map.

        Args:
            tools: List of callable functions to register as tools.

        Raises:
            KISSError: If a tool with the same name is already registered.
        """
        for tool in tools:
            if tool.__name__ in self.function_map:
                error_msg = (
                    f"Tool {tool.__name__} already registered for agent "
                    f"{self.name} with id {self.id}."
                )
                raise KISSError(error_msg)
            self.function_map[tool.__name__] = tool

    def _update_tokens_and_budget_from_response(self, response: Any) -> None:
        """Updates token counter and budget from API response."""
        try:
            usage = self.model.extract_input_output_token_counts_from_response(response)
            if len(usage) == 4:
                input_tokens, output_tokens, cache_read, cache_write = usage
                cache_write_1h = 0
            else:
                input_tokens, output_tokens, cache_read, cache_write, cache_write_1h = (
                    usage
                )
            self.total_tokens_used += (
                input_tokens + output_tokens + cache_read + cache_write + cache_write_1h
            )
            cost = calculate_cost(
                self.model.model_name,
                input_tokens,
                output_tokens,
                cache_read,
                cache_write,
                cache_write_1h,
            )
            self.budget_used += cost
        except KISSError:
            raise
        except Exception as e:  # pragma: no cover
            logger.debug("Exception caught", exc_info=True)
            logger.error(
                "Error updating tokens and budget from response: %s", e, exc_info=True
            )

    def _get_usage_info_string(self) -> str:
        """Returns a compact single-line usage information string."""
        try:
            max_tokens = get_max_context_length(self.model.model_name)
            capped_tokens = self.total_tokens_used % max_tokens
            return (
                f"Steps: {self.step_count}/{self.max_steps}, "
                f"Tokens: {capped_tokens:,}/{max_tokens:,}, "
                f"Budget: ${self.budget_used:.4f}/${self.max_budget:.2f}, "
            )
        except Exception:  # pragma: no cover
            logger.debug("Exception caught", exc_info=True)
            return f"Steps: {self.step_count}/{self.max_steps}"

    def _report_model_pricing(self) -> None:
        """Print the exact prices this run will be billed at.

        The figures come from the same table :func:`calculate_cost`
        consults, so what is shown here is what ``budget_used`` is
        computed from — including a cache tier that was derived rather
        than quoted by the provider, which is worth seeing before
        trusting a reported cost.
        """
        name = self.model.model_name
        info = get_model_pricing(name)
        if info is None:
            logger.warning(
                "No pricing entry for model '%s': this run will report $0.00 and "
                "the $%.2f budget cannot be enforced.",
                name,
                self.max_budget,
            )
            self._print_pricing(f"{name}: no pricing available, cost tracking is off.")
            return

        rows: list[tuple[str, float, str]] = [
            ("input", info.input_price_per_1M, ""),
            ("output", info.output_price_per_1M, ""),
        ]
        # A ``None`` cache price is not free: ``calculate_cost`` bills it
        # at the uncached input rate.
        for label, price in (
            ("cache read", info.cache_read_price_per_1M),
            ("cache write", info.cache_write_price_per_1M),
            ("cache write 1h", info.cache_write_1h_price_per_1M),
        ):
            if price is not None:
                rows.append((label, price, ""))
            elif label != "cache write 1h":
                rows.append((label, info.input_price_per_1M, "billed as input"))

        width = max(len(label) for label, _, _ in rows)
        lines = [f"Pricing for {name} (USD per 1M tokens):"]
        lines += [
            f"  {label:<{width}}  {_format_price(price)}"
            + (f"  ({note})" if note else "")
            for label, price, note in rows
        ]
        tier = get_long_context_pricing(name)
        if tier is not None:
            threshold, tier_input, tier_output, tier_cached = tier
            lines.append(
                f"  above {threshold:,} tokens: input {_format_price(tier_input)}, "
                f"output {_format_price(tier_output)}, "
                f"cache read {_format_price(tier_cached)}"
            )
        lines.append(f"  context: {info.context_length:,} tokens")

        if not info.input_price_per_1M and not info.output_price_per_1M:
            logger.warning(
                "Model '%s' is priced at zero: every step will report $0.00, so the "
                "$%.2f budget cannot stop this run. Subscription-billed endpoints "
                "and models missing provider pricing both look like this.",
                name,
                self.max_budget,
            )
            lines.append("  WARNING: zero pricing, the budget limit cannot be enforced")

        self._print_pricing("\n".join(lines))

    def _print_pricing(self, text: str) -> None:
        """Surface the pricing report on the printer, or the log without one."""
        if self.printer:
            self.printer.print(text, type="usage_info")
        else:
            logger.info(text)

    def _get_wrapup_notice(self) -> str:
        """Return the wrap-up advice, or an empty string when not yet due."""
        if self.wrapup_steps <= 0 or not self.wrapup_notice:
            return ""
        remaining = max(self.max_steps - self.step_count, 0)
        # The notice rides the NEXT request, so trigger one step early to
        # actually warn the model for ``wrapup_steps`` turns.
        if remaining > self.wrapup_steps:
            return ""
        return f"\n\nOnly {remaining} steps left. {self.wrapup_notice}"

    def _finish_step_threshold(self) -> int:
        """Return the first step on which :meth:`finish` may succeed."""
        max_steps = max(getattr(self, "max_steps", 100), 0)
        return (max_steps * FINISH_STEP_THRESHOLD_PERCENT + 99) // 100

    def _can_finish(self) -> bool:
        """Return whether enough of the step budget has been exhausted."""
        return self.step_count >= self._finish_step_threshold()

    def _finish_unavailable_message(self) -> str:
        """Return feedback for a premature :meth:`finish` call."""
        return (
            "This tool can only be called after "
            f"{self._finish_step_threshold()} steps are exhausted"
        )

    def _finish_tool_description(self) -> str:
        """Return the run-specific description exposed to the model."""
        return (
            "Finish with the final answer. This tool can only be called after "
            f"{self._finish_step_threshold()} steps are exhausted."
        )

    def finish(self, result: str) -> str:
        """This tool can only be called after 90% of the steps are exhausted.

        Args:
            result (str): The result generated by the agent.

        Returns:
            The task result, or feedback when the call is premature.
        """
        if not self._can_finish():
            return self._finish_unavailable_message()
        return result
