import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_KNOWN_ROLES = [
    "Sales Executive",
    "Research Scientist",
    "Laboratory Technician",
    "Manufacturing Director",
    "Healthcare Representative",
    "Manager",
    "Sales Representative",
    "Research Director",
    "Human Resources",
]
_KNOWN_DEPARTMENTS = [
    "Research & Development",
    "Human Resources",
    "Sales",
]


def _extract_role_and_dept(text: str) -> tuple[str | None, str | None]:
    lower = text.lower()
    role = next((r for r in _KNOWN_ROLES if r.lower() in lower), None)
    dept = next((d for d in _KNOWN_DEPARTMENTS if d.lower() in lower), None)
    if dept is None and "r&d" in lower:
        dept = "Research & Development"
    if dept is None and role == "Human Resources":
        dept = "Human Resources"
    return role, dept


def _extract_employee_features(text: str) -> dict[str, Any] | None:
    role, dept = _extract_role_and_dept(text)
    if role is None or dept is None:
        return None

    income_match = re.search(r"\$?\s*([0-9][0-9,]{2,})\s*/?\s*(?:mo|month|usd)?", text, re.I)
    years_co_match = re.search(r"(\d+)\s*(?:yrs?|years?)\s+at\s+(?:the\s+)?company", text, re.I)
    promo_match = re.search(r"(\d+)\s*(?:yrs?|years?)\s+since\s+(?:last\s+)?promotion", text, re.I)
    overtime_match = re.search(r"overtime\s*[=:]\s*(yes|no)", text, re.I)
    js_match = re.search(r"jobsatisfaction\s*[=:]\s*([1-4])", text, re.I)
    wlb_match = re.search(r"worklifebalance\s*[=:]\s*([1-4])", text, re.I)

    if not all([income_match, years_co_match, promo_match, overtime_match, js_match, wlb_match]):
        return None

    return {
        "OverTime": overtime_match.group(1).capitalize(),
        "JobRole": role,
        "Department": dept,
        "JobSatisfaction": int(js_match.group(1)),
        "WorkLifeBalance": int(wlb_match.group(1)),
        "MonthlyIncome": float(income_match.group(1).replace(",", "")),
        "YearsAtCompany": int(years_co_match.group(1)),
        "YearsSinceLastPromotion": int(promo_match.group(1)),
    }


def _format_tool_synthesis(tool_outputs: list[tuple[str, dict[str, Any]]]) -> str:
    lines: list[str] = ["[DEMO MODE — grounded in real ML / Neo4j / ChromaDB tool outputs]\n"]
    ml_results = [out for name, out in tool_outputs if name == "predict_attrition_tool"]
    graph_results = [out for name, out in tool_outputs if name == "query_role_support_tool"]
    vector_results = [out for name, out in tool_outputs if name == "search_hr_policies_tool"]

    if ml_results:
        if len(ml_results) >= 2 and all(r.get("status") == "ok" for r in ml_results[:2]):
            base, mod = ml_results[0], ml_results[1]
            delta = round((mod["attrition_probability"] - base["attrition_probability"]) * 100, 1)
            lines.append("**What-If Attrition Comparison:**")
            lines.append(
                f"- Baseline: {base['attrition_percentage']} ({base['risk_level']} risk) | "
                f"OverTime={base['inputs_used']['OverTime']}, JobSatisfaction={base['inputs_used']['JobSatisfaction']}"
            )
            lines.append(
                f"- Improved: {mod['attrition_percentage']} ({mod['risk_level']} risk) | "
                f"OverTime={mod['inputs_used']['OverTime']}, JobSatisfaction={mod['inputs_used']['JobSatisfaction']} "
                f"(change: {delta:+.1f} percentage points)"
            )
            lines.append(f"- Note: {base['disclaimer']}\n")
        else:
            for r in ml_results:
                if r.get("status") == "ok":
                    lines.append("**Attrition Risk Assessment:**")
                    lines.append(
                        f"- Probability: {r['attrition_percentage']} ({r['risk_level']} risk)"
                    )
                    lines.append(f"- Note: {r['disclaimer']}\n")
                else:
                    lines.append(f"**ML Tool Error ({r.get('error_type')}):** {r.get('message')}\n")

    if graph_results:
        for r in graph_results:
            if r.get("status") == "ok":
                label = r.get("job_role") or r.get("department")
                lines.append(f"**Eligible Support Programs ({label}):**")
                benefits = [f"{b['id']} ({b['name']})" for b in r.get("benefits", [])]
                trainings = [f"{t['id']} ({t['name']})" for t in r.get("trainings", [])]
                policies = [f"{p['policy_id']} ({p['title']})" for p in r.get("related_policies", [])]
                lines.append(f"- Benefits: {', '.join(benefits) if benefits else 'None'}")
                lines.append(f"- Training: {', '.join(trainings) if trainings else 'None'}")
                if policies:
                    lines.append(f"- Governing Policies: {', '.join(policies)}")
                lines.append("")
            else:
                lines.append(f"**Graph Tool Error ({r.get('error_type')}):** {r.get('message')}\n")

    if vector_results:
        for r in vector_results:
            if r.get("status") == "ok":
                lines.append("**Relevant HR Policy Citations:**")
                for hit in r.get("results", []):
                    snippet = " ".join(str(hit.get("passage", "")).split())[:180]
                    lines.append(
                        f"- [{hit.get('policy_id')}] {hit.get('doc_title')} — "
                        f"{hit.get('section')} (score={hit.get('relevance_score')}): {snippet}..."
                    )
                lines.append("")
            else:
                lines.append(f"**Vector Tool Error ({r.get('error_type')}):** {r.get('message')}\n")

    return "\n".join(lines).strip()


class DemoHRChatModel(BaseChatModel):
    """Deterministic offline chat model for exercising the real LangGraph workflow without an API key."""

    model_name: str = "demo-hr-router"

    @property
    def _llm_type(self) -> str:
        return "demo-hr-router"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DemoHRChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_human_idx = -1
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx

        current_human = (
            str(messages[last_human_idx].content) if last_human_idx >= 0 else ""
        )
        turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
        tool_outputs: list[tuple[str, dict[str, Any]]] = []
        for msg in turn_messages:
            if isinstance(msg, ToolMessage):
                try:
                    parsed = json.loads(str(msg.content))
                except json.JSONDecodeError:
                    parsed = {"status": "ok", "raw": str(msg.content)}
                tool_outputs.append((msg.name or "tool", parsed))

        called_names = [name for name, _ in tool_outputs]
        lower = current_human.lower()

        # Check previous human messages for what-if follow-ups
        all_humans = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
        features = _extract_employee_features(current_human)
        if features is None and len(all_humans) >= 2 and any(
            kw in lower for kw in ("what if", "what-if", "same ", "stopped", "improved")
        ):
            for prev in reversed(all_humans[:-1]):
                prev_features = _extract_employee_features(prev)
                if prev_features is not None:
                    features = prev_features
                    break

        is_what_if = any(
            kw in lower for kw in ("what if", "what-if", "if we stopped", "compare", "changed")
        )

        # 1. What-if scenario (two ML calls)
        if is_what_if and features is not None:
            if len([n for n in called_names if n == "predict_attrition_tool"]) == 0:
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "predict_attrition_tool", "args": features, "id": "demo_ml_base"}
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            if len([n for n in called_names if n == "predict_attrition_tool"]) == 1:
                modified = dict(features)
                if "overtime" in lower or "stopped" in lower:
                    modified["OverTime"] = "No"
                js_mod = re.search(r"satisfaction\s*(?:to|=)\s*([1-4])", lower)
                if js_mod:
                    modified["JobSatisfaction"] = int(js_mod.group(1))
                elif modified["JobSatisfaction"] < 3:
                    modified["JobSatisfaction"] = 3
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "predict_attrition_tool", "args": modified, "id": "demo_ml_mod"}
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=_format_tool_synthesis(tool_outputs)))]
            )

        # 2. Full employee risk profile (+ optional graph & policy lookup)
        if features is not None:
            if "predict_attrition_tool" not in called_names:
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "predict_attrition_tool", "args": features, "id": "demo_ml_1"}
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            if (
                any(k in lower for k in ("support", "benefit", "training", "program", "retention", "plan"))
                and "query_role_support_tool" not in called_names
            ):
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "query_role_support_tool",
                            "args": {
                                "job_role": features["JobRole"],
                                "department": features["Department"],
                            },
                            "id": "demo_graph_1",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            if (
                any(k in lower for k in ("polic", "cite", "retention", "plan", "overtime", "burnout"))
                and "search_hr_policies_tool" not in called_names
            ):
                query = "overtime burnout limits and retention guidelines"
                if features["OverTime"] == "No":
                    query = "employee retention check-in and learning development policy"
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_hr_policies_tool",
                            "args": {"query": query, "top_k": 3},
                            "id": "demo_vec_1",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=_format_tool_synthesis(tool_outputs)))]
            )

        # 3. Missing info for attrition prediction -> 0 tool calls clarifying question
        if any(k in lower for k in ("leave", "attrition", "risk", "quit")) and features is None:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "[DEMO MODE] To estimate attrition risk without guessing, please provide all 8 required fields:\n"
                                "- JobRole (e.g., Sales Executive, Research Scientist)\n"
                                "- Department (Sales, Research & Development, or Human Resources)\n"
                                "- MonthlyIncome (USD > 0)\n"
                                "- YearsAtCompany (0–50) and YearsSinceLastPromotion (0–50, <= YearsAtCompany)\n"
                                "- OverTime ('Yes' or 'No')\n"
                                "- JobSatisfaction (1–4) and WorkLifeBalance (1–4)"
                            )
                        )
                    )
                ]
            )

        # 4. Graph lookup only (benefits / trainings for role or department)
        role, dept = _extract_role_and_dept(current_human)
        if (role or dept) and any(
            k in lower for k in ("benefit", "training", "program", "eligible", "support", "role")
        ):
            if "query_role_support_tool" not in called_names:
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "query_role_support_tool",
                            "args": {"job_role": role, "department": dept},
                            "id": "demo_graph_only",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=_format_tool_synthesis(tool_outputs)))]
            )

        # 5. Default / HR policy search (1 tool early stop)
        if "search_hr_policies_tool" not in called_names:
            query = current_human.strip() if len(current_human.strip()) >= 2 else "HR retention policy"
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_hr_policies_tool",
                        "args": {"query": query[:300], "top_k": 3},
                        "id": "demo_vec_only",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=_format_tool_synthesis(tool_outputs)))]
        )
