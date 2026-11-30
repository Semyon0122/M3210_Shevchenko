"""Small local corpus. Search arguments never select a path."""

import re
from pathlib import Path

from app.lab3.contracts import Material, Passage

DATA = Path(__file__).with_name("data") / "materials"
CATALOG_URI = "materials://catalog"
CATALOG = (
    Material(id="mcp", title="Назначение MCP"),
    Material(id="llm", title="Контекст и структурированный вывод"),
    Material(id="delivery", title="Идемпотентность и доставка"),
)
STOP = {
    "объясни",
    "учебным",
    "учебных",
    "материалам",
    "материалах",
    "найди",
    "определение",
    "правила",
    "конспекте",
    "относятся",
    "составь",
    "краткое",
    "объяснение",
    "документам",
    "какие",
    "такое",
    "расскажи",
    "покажи",
}


def lexemes(text: str) -> set[str]:
    words = re.findall(r"[\w]+", text.casefold().replace("ё", "е"))
    return {word[:6] for word in words if (len(word) >= 4 or word == "mcp") and word not in STOP}


def search(query: str, limit: int) -> list[Passage]:
    wanted = lexemes(query)
    ranked = []
    for document in CATALOG:
        sections = (DATA / f"{document.id}.md").read_text(encoding="utf-8").split("\n\n")
        for text in sections[1:]:
            excerpt = " ".join(text.split())
            score = len(wanted & lexemes(excerpt))
            if score:
                ranked.append(
                    (score, Passage(id=document.id, title=document.title, excerpt=excerpt[:700]))
                )
    ranked.sort(key=lambda candidate: candidate[0], reverse=True)
    return [passage for _, passage in ranked[:limit]]
