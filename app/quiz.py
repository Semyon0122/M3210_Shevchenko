"""Один ход викторины: первый вопрос, повторная попытка или следующий вопрос."""

import re

from app.dialogs import build_messages
from app.llm import ModelClient, ModelError
from app.prompts import MODE_PROMPTS

GRADE_PROMPT = [
    {
        "role": "system",
        "content": (
            "Ты преподаватель. Проверь ответ ученика на заданный вопрос. Если ответ "
            "правильный, начни с ВЕРНО и кратко объясни почему. Если ответ ошибочный "
            "или неполный, начни с ПОВТОРИ и дай одну подсказку для повторной попытки. "
            "Пиши по-русски. Следующий вопрос задаст программа."
        ),
    },
    {"role": "user", "content": "Вопрос: Сколько элементов в [1, 1]?\nОтвет ученика: Один"},
    {"role": "assistant", "content": "ПОВТОРИ. Каждое вхождение считается отдельно."},
    {
        "role": "user",
        "content": "Вопрос: Какой индекс у первого элемента списка?\nОтвет ученика: 0",
    },
    {"role": "assistant", "content": "ВЕРНО. Отсчёт индексов начинается с нуля."},
]


def first_question(text: str) -> str:
    # A small model can append an answer or a numbered list. Show just one question.
    prefix, mark, _ = text.partition("?")
    if not mark or not prefix.strip():
        return ""
    line = re.split(r"\n|(?<=[.!])\s+", prefix.strip())[-1].strip(" \t*-")
    line = re.sub(r"^\d+[.)]\s*", "", line).strip()
    if not line or re.search(
        r"зада(ва|ть|й).*вопрос|вопрос.*задать|у (вас|тебя).*вопрос", line, re.I
    ):
        return ""
    return line + "?"


async def quiz_reply(
    model: ModelClient,
    context: tuple[str, str] | None,
    prompt: str,
    temperature: float,
    max_chars: int,
) -> str:
    topic, last_reply = context or (prompt, "")
    previous = first_question(last_reply.rsplit("\n\n", 1)[-1])
    feedback = ""
    if previous:
        submission = f"Тема: {topic}\nВопрос: {previous}\nОтвет ученика: {prompt}"
        messages = build_messages(GRADE_PROMPT, [], submission, max_chars)
        grade = (await model.complete(messages, temperature)).strip()
        if not grade:
            raise ModelError("Пустой ответ при проверке викторины")
        result = re.fullmatch(r"(ВЕРНО|ПОВТОРИ)\b[\s.:,!—–-]*(.*)", grade, re.I | re.S)
        if not result:
            return f"Не удалось оценить ответ. Попробуйте сформулировать его иначе.\n\n{previous}"
        comment = result[2].strip()
        if result[1].upper() == "ПОВТОРИ":
            return f"Попробуйте ещё раз. {comment}".rstrip() + f"\n\n{previous}"
        feedback = f"Верно! {comment}".rstrip() + "\n\n"

    request = topic
    if previous:
        request = f"Тема: {topic}\nУже задан вопрос: {previous}\nЗадай другой вопрос по этой теме."
    messages = build_messages(MODE_PROMPTS["quiz"], [], request, max_chars)
    raw = await model.complete(messages, temperature)
    if not raw.strip():
        raise ModelError("Пустой ответ при подготовке вопроса")
    question = first_question(raw)
    if not question or question.casefold() == previous.casefold():
        question = f"Какой пример иллюстрирует тему «{topic[:200]}»?"
        if question == previous:
            question = f"Какую ошибку часто допускают при изучении темы «{topic[:200]}»?"
    return feedback + question
