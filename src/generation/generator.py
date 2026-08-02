"""
Grounded generation: (y_q, Pi_q) = g_theta(q, E_q) — Eq. 14/15.
Produces an answer plus claim-level provenance mapping each generated
statement to the raw evidence element(s) that support it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import requests

from src.graph.schema import Element

SYSTEM_PROMPT = """You are a technical documentation assistant. Answer the \
user's question using ONLY the evidence provided below. Each evidence item \
has an id. For every claim in your answer, cite the evidence id(s) that \
support it using the format [evidence:<id>].

If the evidence is insufficient or contradictory (e.g. conflicting versions), \
say so explicitly rather than guessing.

Return your response as JSON with this shape:
{
  "answer": "<final answer text with inline [evidence:<id>] citations>",
  "claims": [
    {"claim": "<atomic claim text>", "evidence_ids": ["<id>", ...]}
  ]
}
"""


@dataclass
class GroundedAnswer:
    answer: str
    claims: list[dict]  # [{"claim": str, "evidence_ids": [str, ...]}]


class Generator:
    """
    Pluggable generation backend, controlled by the LLM_PROVIDER env var:

      - "ollama" (default): FREE, runs entirely on your machine.
            1. Install Ollama: https://ollama.com/download
            2. Pull a model once:  ollama pull llama3.1
            3. That's it — no API key needed, no cost.
      - "anthropic": paid, uses your ANTHROPIC_API_KEY, higher quality.

    Swap providers with zero code changes by editing .env:
        LLM_PROVIDER=ollama
        OLLAMA_MODEL=llama3.1
    """

    def __init__(self, model: str | None = None):
        self.provider = os.environ.get("LLM_PROVIDER", "ollama")

        if self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            self.model = model or "claude-sonnet-4-6"
        elif self.provider == "ollama":
            self.ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
            self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {self.provider}")

    def generate(self, query: str, evidence: list[Element]) -> GroundedAnswer:
        evidence_block = self._format_evidence(evidence)
        user_content = f"Question: {query}\n\nEvidence:\n{evidence_block}"

        if self.provider == "anthropic":
            text = self._call_anthropic(user_content)
        else:
            text = self._call_ollama(user_content)

        return self._parse_response(text)

    def _call_anthropic(self, user_content: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    def _call_ollama(self, user_content: str) -> str:
        """Calls a locally running Ollama server — free, no internet required after model pull."""
        response = requests.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def _format_evidence(self, evidence: list[Element]) -> str:
        lines = []
        for element in evidence:
            content = element.raw if isinstance(element.raw, str) else json.dumps(element.raw)[:500]
            lines.append(f"[id: {element.id}] ({element.type.value}) {content}")
        return "\n\n".join(lines)

    def _parse_response(self, text: str) -> GroundedAnswer:
        # TODO: harden against non-JSON responses (retry with stricter prompt,
        # or use Claude's structured output / tool-use for guaranteed JSON).
        cleaned = text.replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(cleaned)
            return GroundedAnswer(answer=parsed["answer"], claims=parsed.get("claims", []))
        except (json.JSONDecodeError, KeyError):
            return GroundedAnswer(answer=text, claims=[])
