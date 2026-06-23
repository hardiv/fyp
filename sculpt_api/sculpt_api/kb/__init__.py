"""Knowledge base package for declarative fitness data."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Protocol

from sculpt_api.kb.exercises import DEFAULT_KB


class ExerciseKB(Protocol):
	"""Protocol for injectable exercise knowledge bases used by the engine."""

	def get_exercise(self, exercise_id: str) -> Dict[str, Any]:
		...

	def evaluate_overload_risk(
		self,
		*,
		planned_intensity: float,
		demanded_muscles: Mapping[str, float],
		fatigue: Mapping[str, float],
		config: Mapping[str, Any],
	) -> bool:
		...


__all__ = ["ExerciseKB", "DEFAULT_KB"]
