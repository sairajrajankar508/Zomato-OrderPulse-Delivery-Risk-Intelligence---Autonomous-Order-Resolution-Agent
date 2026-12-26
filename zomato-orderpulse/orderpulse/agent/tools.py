"""The whitelisted tools and their argument schemas."""

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from orderpulse.agent.ledger import Ledger, build_executors
from orderpulse.agent.timeline import TimelineStore
from orderpulse.core.protocols import Predictor, Retriever
from orderpulse.core.types import Action, Frozen, OrderFeatures, ToolSpec

ORDER_ID = r"^ZMT-[A-Z]+-\d{8}-\d{6}$"
Section = Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"]


class ToolError(ValueError):
    """Unknown tool or invalid arguments."""


class PredictRiskArgs(Frozen):
    """Arguments of ``predict_order_risk``."""

    order_id: str = Field(pattern=ORDER_ID)


class SearchPolicyArgs(Frozen):
    """Arguments of ``search_zomato_policy_rag``."""

    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: Section | None = None
    is_gold: bool = False


class ExecuteActionArgs(Frozen):
    """Arguments of ``execute_resolution_action``."""

    order_id: str = Field(max_length=40)
    action: Action
    credit_inr: int = Field(ge=0, le=500)
    message: str = Field(max_length=600)
    clause_ids: list[str] = Field(min_length=1)
    trace_id: str = Field(max_length=40)


class TimelineArgs(Frozen):
    """Arguments of ``get_order_timeline``."""

    order_id: str = Field(pattern=ORDER_ID)
    as_of: str | None = None


class Toolbox:
    """Validates arguments and dispatches to the implementations."""

    def __init__(
        self,
        predictor: Predictor,
        features: Callable[[str], OrderFeatures | None],
        retriever: Retriever,
        timelines: TimelineStore,
        ledger: Ledger,
    ) -> None:
        """Wire the tools to their backends."""
        self.predictor, self.features = predictor, features
        self.retriever, self.timelines = retriever, timelines
        self.executors = build_executors(ledger)
        self.registry: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[Any]]]] = {
            "predict_order_risk": (PredictRiskArgs, self._predict),
            "search_zomato_policy_rag": (SearchPolicyArgs, self._search),
            "execute_resolution_action": (ExecuteActionArgs, self._execute),
            "get_order_timeline": (TimelineArgs, self._timeline),
        }

    def specs(self) -> list[ToolSpec]:
        """Descriptions for an LLM."""
        return [
            ToolSpec(
                name=name,
                description=(model.__doc__ or name).strip(),
                parameters=model.model_json_schema(),
            )
            for name, (model, _) in self.registry.items()
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Run a whitelisted tool.

        Raises:
            ToolError: For unknown names or arguments that fail validation.
        """
        if name not in self.registry:
            raise ToolError(f"unknown tool {name!r}")
        model, handler = self.registry[name]
        try:
            parsed = model.model_validate(arguments)
        except ValidationError as error:
            raise ToolError(
                f"invalid arguments for {name}: {error.error_count()} errors"
            ) from error
        return await handler(parsed)

    async def _predict(self, args: PredictRiskArgs) -> Any:
        order = self.features(args.order_id)
        return None if order is None else await self.predictor.predict(order)

    async def _search(self, args: SearchPolicyArgs) -> Any:
        filters: dict[str, str] | None = None
        if args.section is not None:
            filters = {"section": str(args.section)}
        found = await self.retriever.search(args.query, args.k, filters)
        return [c for c in found if args.is_gold or c.section != "gold"]

    async def _execute(self, args: ExecuteActionArgs) -> Any:
        return self.executors[args.action].execute(
            args.order_id, args.credit_inr, args.message, args.trace_id
        )

    async def _timeline(self, args: TimelineArgs) -> Any:
        return self.timelines.get(args.order_id, args.as_of)
