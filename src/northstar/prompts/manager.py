"""Prompt template manager using Jinja2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape


class PromptManager:
    """Loads and renders versioned Jinja2 prompt templates."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        if templates_dir is None:
            templates_dir = Path(__file__).parent / "templates"
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(default=False),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(self, template_name: str, **kwargs: Any) -> str:
        """Render template with variables.

        Args:
            template_name: e.g. 'system.j2', 'rag_answer.j2', 'query_rewrite.j2'
            **kwargs: Variables passed into template
        """
        if not template_name.endswith(".j2"):
            template_name += ".j2"
        template = self._env.get_template(template_name)
        return template.render(**kwargs).strip()


default_prompt_manager = PromptManager()
