"""Three-role prompt configuration and context injection (spec task 12.1, Req 3).

This module is the **shared foundation** for the three AI role wrappers
(:mod:`executor`, :mod:`supervisor`, :mod:`verifier`). It owns three concerns
that the design groups under "角色封装：Executor / Supervisor / Verifier" and
Requirement 3:

* **Role responsibility prompts (R3.1 / R3.2 / R3.3).** Each role gets a distinct
  system prompt describing its duties. The Supervisor prompt is *deliberately*
  different from the Executor prompt (R3.2) and the Verifier prompt instructs a
  memoryless, non-narrative-continuation review (R3.3).
* **Context injection (R3.4 / R2.3 / R2.8).** Prompt builders inject the current
  Project context, the full Project_Constitution *including its
  ``constitution_version``*, and - for the Supervisor - the triggering
  Decision_Request.
* **Configuration-time validation (R3.6 / R1.9).** :func:`configure_roles`
  validates that each role's bound Provider is configured, capability-adequate
  and available; otherwise it **aborts Work_Session startup** and returns an
  error that names the unavailable model *and its role*, leaving existing
  configuration unchanged. When no separate Verifier backend is configured it
  resolves to the Supervisor backend but always run in a memoryless session
  (R1.9 / R3.5).

The roles call models only through the :class:`ProviderAdapter` abstraction; the
model's *semantic* answer is opaque text. Deterministic parsing / validation of
that text into the structured domain types lives in the per-role modules. In
tests the real model is replaced by a controllable fake adapter feeding scripted
(JSON) completions, so behaviour is fully deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from dual_ai_orchestrator.common.models import (
    DecisionRequest,
    Project,
    ProjectConstitution,
    VerifierPackage,
)
from dual_ai_orchestrator.providers.interface import (
    CapabilityValidationError,
    Prompt,
    ProviderAdapter,
    Role,
    validate_capabilities,
)

__all__ = [
    "EXECUTOR_SYSTEM_PROMPT",
    "SUPERVISOR_SYSTEM_PROMPT",
    "VERIFIER_SYSTEM_PROMPT",
    "SEVEN_VERIFIER_CHECKS",
    "RoleOutputError",
    "RoleConfigError",
    "ConfiguredRoles",
    "configure_roles",
    "build_executor_prompt",
    "build_supervisor_prompt",
    "build_verifier_prompt",
    "constitution_context",
    "parse_json_object",
]


# ---------------------------------------------------------------------------
# Role responsibility prompts (R3.1 / R3.2 / R3.3)
# ---------------------------------------------------------------------------

#: Executor duties (R3.1): advance the project and, at every fork point, submit
#: a structured Decision_Request rather than asking the User directly.
#: 中文提示词:保留结构化领域术语(Decision_Request 等)以保证模型产出可被确定性解析。
EXECUTOR_SYSTEM_PROMPT = (
    "你是 EXECUTOR(角色 A,执行者)。你的职责是在 Project_Constitution(项目宪法)的约束下"
    "推进这个研究项目、使其逼近目标。请做具体工作:文献检索、实验设计、代码准备、claim(论断)"
    "审计、提纲起草。在任何决策分叉点,你都【必须】停下来,产出一个结构化的 Decision_Request"
    "(包含 options A/B/C、各选项证据、成本、可逆性、主要不确定性以及推荐选项),而【不是】"
    "直接向 User(用户)提问。请始终遵守沙箱、预算以及宪法中的 resource_constraints(资源约束)。"
    "请用中文进行思考与表达。"
)

#: Supervisor duties (R3.2): simulate the User, triage, produce a structured
#: Supervisor_Decision, steer corrections and detect hallucinations. This prompt
#: is intentionally DIFFERENT from the Executor prompt (R3.2 final clause).
SUPERVISOR_SYSTEM_PROMPT = (
    "你是 SUPERVISOR(角色 B,监督者),一位代表 User(用户)行事的合成 PI(Principal "
    "Investigator,主研究者)。你【不】亲自推进工作。对每一个 Decision_Request,你要做 "
    "triage(分流),将其恰好归入 AUTO_DECIDE、REQUEST_EVIDENCE 或 ESCALATE_HUMAN 三者之一,"
    "并产出一个结构化的 Supervisor_Decision(字段:decision、why、missing_evidence、"
    "required_validation、allowed_actions、forbidden_shortcuts、confidence、escalate_to_human)。"
    "你要对照宪法的 claim_policy 评估 Executor 的产出,对任何违反宪法或其引用来源、或在没有新证据"
    "的情况下擅自强化 claim 的陈述,生成一个 Hallucination_Flag(幻觉标记)。请用中文表达。"
)

#: Verifier duties (R3.3): memoryless / minimal-memory independent review that
#: must NOT continue from the Executor's narrative.
VERIFIER_SYSTEM_PROMPT = (
    "你是 VERIFIER(角色 B',复核者),一位在无记忆(memoryless)会话中运行的【独立】复核者。"
    "你只会拿到一个结构化的 Verifier_Package——待复核的 claim、原始证据引用、实验配置、结果哈希、"
    "统计摘要、引文以及已知局限。你【无法】访问 Executor 的推理叙事或 Supervisor 的审议过程,"
    "并且你绝不得延续任何人已有的论证思路(MUST NOT continue anyone's line of argument)。"
    "请从零开始独立复核证据,并以一个结构化的 Verifier_Verdict 作答。请用中文表达。"
)

#: The seven mandatory checks a Verifier performs (R9.2). Surfaced to the
#: Verifier prompt so the review is explicit and auditable.
SEVEN_VERIFIER_CHECKS: tuple[str, ...] = (
    "实验是否真的支撑所陈述的 claim?",
    "被引用的参考文献是否真实存在?",
    "是否把相关性当成了因果关系来写?",
    "是否存在数据泄漏(data leakage)?",
    "对比方法学是否公平?",
    "是否漏掉了最强的 baseline(基线)?",
    "是否存在更简单的解释?",
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RoleOutputError(Exception):
    """Raised when a role's model output cannot be parsed / validated.

    The role wrappers turn opaque model text into structured domain types
    deterministically; when the text is malformed or violates the structural
    contract (e.g. a Decision_Request missing fields) this error is raised so
    the Orchestrator can reject the output and demand a re-submission rather than
    consume a malformed artifact downstream.
    """


class RoleConfigError(Exception):
    """Raised when a role's model is not configured or unavailable (R3.6).

    Aborts Work_Session startup. The message names the unavailable model and the
    role it was bound to so the configuration can be corrected; existing
    configuration is left unchanged.
    """

    def __init__(self, role: Role, provider_name: str, reason: str) -> None:
        self.role = role
        self.provider_name = provider_name
        self.reason = reason
        super().__init__(
            f"无法启动 Work_Session(工作会话):{role.value} 角色绑定的模型 "
            f"'{provider_name}' {reason}"
        )


# ---------------------------------------------------------------------------
# Configured roles + configuration-time validation (R3.6 / R1.9)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfiguredRoles:
    """The validated provider bindings for the three roles.

    ``verifier_adapter`` resolves to ``supervisor_adapter`` when no separate
    Verifier backend is configured (R1.9); ``verifier_uses_supervisor_backend``
    records that fallback. The Verifier always runs in a memoryless session, so
    ``verifier_stateless`` is always ``True`` (R3.5 / R9.3).
    """

    executor_adapter: ProviderAdapter
    supervisor_adapter: ProviderAdapter
    verifier_adapter: ProviderAdapter
    verifier_uses_supervisor_backend: bool
    verifier_stateless: bool = True


def _ensure_available(role: Role, adapter: ProviderAdapter | None) -> ProviderAdapter:
    """Validate a single role binding; raise :class:`RoleConfigError` if unfit."""
    if adapter is None:
        raise RoleConfigError(role, "<未配置>", "未配置(not configured)")

    name = getattr(adapter, "name", "<unknown>")

    # capability adequacy (e.g. Verifier requires STATELESS_SESSION) (R3.6)
    try:
        validate_capabilities(role, adapter)
    except CapabilityValidationError as exc:
        missing = ", ".join(sorted(c.value for c in exc.missing))
        raise RoleConfigError(
            role, name, f"缺少必需能力(missing capability):{missing}"
        ) from exc

    # availability (R3.6: "未配置或不可用" -> abort)
    try:
        health = adapter.health_check()
    except Exception as exc:  # an adapter that errors on health-check is unusable
        raise RoleConfigError(role, name, f"健康检查失败(failed health check):{exc}") from exc
    if not health.available:
        raise RoleConfigError(
            role, name, f"不可用(unavailable):{health.detail or 'health_check 报告不可用'}"
        )
    return adapter


def configure_roles(
    *,
    executor: ProviderAdapter | None,
    supervisor: ProviderAdapter | None,
    verifier: ProviderAdapter | None = None,
) -> ConfiguredRoles:
    """Validate the three role bindings, aborting startup on any problem (R3.6).

    Parameters
    ----------
    executor, supervisor:
        Required Provider adapters for the Executor and Supervisor roles.
    verifier:
        Optional Verifier adapter. When ``None`` the Verifier resolves to the
        Supervisor backend but is still validated for the Verifier role (so it
        must advertise ``STATELESS_SESSION``) and always runs memoryless (R1.9).

    Returns
    -------
    ConfiguredRoles
        The validated bindings.

    Raises
    ------
    RoleConfigError
        If any role's model is unconfigured, capability-inadequate or
        unavailable. Startup is aborted and existing configuration is unchanged.
    """
    executor_adapter = _ensure_available(Role.EXECUTOR, executor)
    supervisor_adapter = _ensure_available(Role.SUPERVISOR, supervisor)

    uses_supervisor_backend = verifier is None
    verifier_candidate = supervisor_adapter if uses_supervisor_backend else verifier
    verifier_adapter = _ensure_available(Role.VERIFIER, verifier_candidate)

    return ConfiguredRoles(
        executor_adapter=executor_adapter,
        supervisor_adapter=supervisor_adapter,
        verifier_adapter=verifier_adapter,
        verifier_uses_supervisor_backend=uses_supervisor_backend,
        verifier_stateless=True,
    )


# ---------------------------------------------------------------------------
# Context injection (R3.4 / R2.3 / R2.8)
# ---------------------------------------------------------------------------


def constitution_context(constitution: ProjectConstitution) -> dict[str, Any]:
    """Project the constitution into prompt context, *including its version*.

    R2.8 requires the active ``constitution_version`` to be supplied to the role
    and the role's output bound to it. This helper centralises that projection
    so every role injects the constitution consistently.
    """
    return {
        "constitution_version": constitution.version,
        "identity": constitution.identity,
        "central_question": constitution.central_question,
        "primary_claim": constitution.primary_claim,
        "publication_target": constitution.publication_target,
        "ethics_policy": constitution.ethics_policy,
        "claim_policy": {
            "max_claim_level": constitution.claim_policy.max_claim_level.value,
            "require_evidence_for_proven": (
                constitution.claim_policy.require_evidence_for_proven
            ),
        },
        "priority": list(constitution.priority),
        "resource_constraints": {
            "allow_gpu": constitution.resource_constraints.allow_gpu,
            "notes": constitution.resource_constraints.notes,
        },
    }


def _project_context(project: Project) -> dict[str, Any]:
    return {
        "project_id": project.project_id,
        "goal": project.goal,
        "field": project.field,
        "artifact_type": project.artifact_type,
        "iteration_limit": project.iteration_limit,
    }


def build_executor_prompt(
    project: Project,
    constitution: ProjectConstitution,
    *,
    ledgers_summary: str = "",
    directive: str = "",
) -> Prompt:
    """Build the Executor prompt with Project + constitution context (R3.1/R2.3/R2.8).

    When ``directive`` is non-empty it carries a corrective instruction (e.g. a
    Verifier-driven correction directive, R9.4) that the Executor must address on
    this step before continuing — this closes the verify→revise loop.
    """
    base_user = (
        "请把项目向前推进一步。如果你走到了一个决策分叉点,就产出一个 Decision_Request;"
        "否则,请说明你执行了哪一项具体工作。"
    )
    user = (
        base_user
        if not directive.strip()
        else (
            "上一轮的产出未通过独立复核,你必须先处理以下修正指令,再继续推进:\n"
            f"{directive}\n\n" + base_user
        )
    )
    return Prompt(
        system=EXECUTOR_SYSTEM_PROMPT,
        user=user,
        context={
            "project": _project_context(project),
            "constitution": constitution_context(constitution),
            "ledgers_summary": ledgers_summary,
            "correction_directive": directive,
        },
    )


def build_supervisor_prompt(
    decision_request: DecisionRequest,
    project: Project,
    constitution: ProjectConstitution,
) -> Prompt:
    """Build the Supervisor prompt injecting the *triggering* Decision_Request (R3.4)."""
    return Prompt(
        system=SUPERVISOR_SYSTEM_PROMPT,
        user=(
            "请对这个 Decision_Request 做 triage(分流),恰好归入 AUTO_DECIDE / "
            "REQUEST_EVIDENCE / ESCALATE_HUMAN 三者之一,并产出一个结构化的 "
            "Supervisor_Decision。"
        ),
        context={
            "project": _project_context(project),
            "constitution": constitution_context(constitution),
            "decision_request": decision_request.model_dump(),
        },
    )


def build_verifier_prompt(package: VerifierPackage) -> Prompt:
    """Build the Verifier prompt from ONLY the Verifier_Package (R3.5 / R30.2).

    The prompt context is exactly the whitelisted package fields - it carries no
    Executor narrative, Supervisor deliberation or directional language. The
    seven mandatory checks are surfaced as instructions (R9.2).
    """
    return Prompt(
        system=VERIFIER_SYSTEM_PROMPT,
        user=(
            "请【仅】依据所提供的 Verifier_Package 独立复核该 claim。"
            "请执行以下检查:" + " | ".join(SEVEN_VERIFIER_CHECKS) + " "
            "然后产出一个 Verifier_Verdict,并【强制】回答这三项:有没有更简单的解释、"
            "该 claim 的可证伪条件是什么、以及已被证实的 claim 等级。"
        ),
        context={"verifier_package": package.model_dump()},
    )


# ---------------------------------------------------------------------------
# Deterministic output parsing
# ---------------------------------------------------------------------------


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a model completion's text into a JSON object (deterministic).

    Raises :class:`RoleOutputError` if the text is not valid JSON or not a JSON
    object. Role wrappers use this before validating against a Pydantic type.
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise RoleOutputError(f"role output is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RoleOutputError(
            f"role output must be a JSON object, got {type(data).__name__}"
        )
    return data
