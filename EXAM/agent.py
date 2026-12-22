"""A bounded read-only agent using OpenAI-compatible Function Calling."""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, APIError

from prompts import SYSTEM_PROMPT
from tools import TOOL_SCHEMAS, execute_tool

load_dotenv(Path(__file__).parent / ".env")

API_KEY = os.getenv("YANDEX_API_KEY")
BASE_URL = os.getenv("YANDEX_BASE_URL")
MODEL = os.getenv("YANDEX_MODEL")
MAX_MODEL_CALLS = 6
MAX_TOOL_CALLS = 12
TEMPERATURE = 0.1
MAX_TOKENS = 2048
TIMEOUT = 60.0


def create_client() -> OpenAI:
    """Reuse the existing Yandex API-Key authentication."""
    if not all((API_KEY, BASE_URL, MODEL)):
        raise ValueError("Заполните настройки Yandex Cloud в .env.")
    return OpenAI(
        api_key=API_KEY, base_url=BASE_URL,
        default_headers={"Authorization": f"Api-Key {API_KEY}"},
        timeout=TIMEOUT, max_retries=0,
    )


def run_agent(question: str, data: pd.DataFrame,
              history: list[dict] | None = None, client: Any = None) -> dict:
    """Return answer, full protocol history and a trace of tool executions."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                *(message for message in (history or []) if message["role"] != "system"),
                {"role": "user", "content": question}]
    trace = []
    tool_count = 0
    model_count = 0
    answer = ""
    status = "ok"
    try:
        client = client if client is not None else create_client()
        for _ in range(MAX_MODEL_CALLS):
            model_count += 1
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOL_SCHEMAS,
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
            )
            message = response.choices[0].message
            calls = message.tool_calls or []
            assistant = {"role": "assistant", "content": message.content}
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning is not None:
                assistant["reasoning_content"] = reasoning
            if not calls:
                answer = message.content or "Модель не вернула текстовый ответ."
                if not message.content:
                    status = "error"
                messages.append(assistant)
                return {"answer": answer, "history": messages, "trace": trace,
                        "status": status, "model_calls": model_count}

            assistant["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {
                    "name": call.function.name, "arguments": call.function.arguments}}
                for call in calls
            ]
            messages.append(assistant)
            for call in calls:
                name = call.function.name
                raw = call.function.arguments
                arguments = raw
                if tool_count >= MAX_TOOL_CALLS:
                    result = {"status": "error", "error": "Достигнут лимит вызовов инструментов."}
                else:
                    tool_count += 1
                    try:
                        arguments = json.loads(raw)
                        result = execute_tool(data, name, arguments)
                    except (ValueError, TypeError):
                        result = {"status": "error", "error": "Некорректный JSON аргументов."}
                    trace.append({"name": name, "arguments": arguments, **result})
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result, ensure_ascii=False, allow_nan=False)})
            if tool_count >= MAX_TOOL_CALLS:
                answer = "Достигнут лимит инструментов. Уточните или разделите запрос."
                status = "limit"
                break
        else:
            answer = "Достигнут лимит обращений к модели. Уточните или разделите запрос."
            status = "limit"
    except APIError as error:
        answer = f"Не удалось обратиться к модели ({type(error).__name__}). Повторите запрос позже."
        status = "error"
    except Exception:
        answer = "Не удалось завершить анализ. Проверьте настройки подключения и повторите запрос."
        status = "error"
    messages.append({"role": "assistant", "content": answer})
    return {"answer": answer, "history": messages, "trace": trace,
            "status": status, "model_calls": model_count}
