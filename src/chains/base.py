"""Abstract base contract for domain automation risk analysis chains."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.llm import GeminiChainExecutor

TOutput = TypeVar("TOutput", bound=BaseModel)


class BaseAnalysisChain(ABC, Generic[TOutput]):
    """Base interface shared by all task-specific LangChain pipelines."""

    task_name: str
    output_schema: type[TOutput]

    def __init__(self, executor: GeminiChainExecutor) -> None:
        self._executor = executor

    @abstractmethod
    def get_prompt(self) -> ChatPromptTemplate:
        """Return the ChatPromptTemplate for this analysis task."""

    def build_chain(self) -> Runnable[dict[str, Any], Any]:
        """Construct the executable LCEL structured-output chain."""
        return self._executor.build_structured_chain(
            prompt=self.get_prompt(),
            output_schema=self.output_schema,
            include_raw=True,
        )

    @abstractmethod
    def analyze(self, payload: dict[str, Any]) -> TOutput:
        """Run the analysis pipeline and return a validated Pydantic result."""
