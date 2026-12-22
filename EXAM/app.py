"""Streamlit interface for the data analyst agent."""

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import run_agent

DEMO_PATH = Path(__file__).parent / "data" / "sales.csv"
EXAMPLES = [
    "Какая категория товаров принесла больше всего выручки? Покажи выручку по всем категориям.",
    "Какая категория товаров имеет наибольшую маржинальность?",
    "Удали из исходного CSV-файла все товары с нулевыми продажами.",
]

st.set_page_config(page_title="Data Analyst Agent", layout="wide")
st.title("Data Analyst Agent")
st.write("Задавайте вопросы о CSV-таблицах. Агент использует инструменты Pandas для анализа данных.")

with st.sidebar:
    st.header("Датасет")
    source = st.radio("Источник", ["Демонстрационные продажи", "Загрузить CSV"])
    uploaded = st.file_uploader("CSV-файл", type=["csv"]) if source == "Загрузить CSV" else None
    st.caption("Модель: DeepSeek V4.1 Flash · Yandex Cloud")
    st.caption("Режим анализа: только чтение")
    clear = st.button("Очистить историю", width="stretch")

if source == "Загрузить CSV" and uploaded is None:
    st.session_state.dataset_id = None
    st.session_state.history = []
    st.session_state.chat = []
    st.info("Загрузите CSV-файл для начала анализа.")
    st.stop()

try:
    contents = uploaded.getvalue() if uploaded is not None else DEMO_PATH.read_bytes()
    data = pd.read_csv(BytesIO(contents))
except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as error:
    st.error(f"Не удалось прочитать CSV ({type(error).__name__}).")
    st.stop()

dataset_id = (source, uploaded.name if uploaded is not None else DEMO_PATH.name,
              hashlib.sha256(contents).hexdigest())
if clear or st.session_state.get("dataset_id") != dataset_id:
    st.session_state.dataset_id = dataset_id
    st.session_state.history = []
    st.session_state.chat = []

with st.sidebar:
    st.write(f"Строк: **{len(data):,}**")
    st.write(f"Столбцов: **{len(data.columns)}**")

with st.expander("Предпросмотр датасета"):
    st.dataframe(data.head(20), width="stretch")

st.subheader("Анализ")
example = None
for index, text in enumerate(EXAMPLES):
    if st.button(text, key=f"example_{index}"):
        example = text


def show_response(item: dict) -> None:
    st.markdown(item["answer"])
    with st.expander(f"Вызовы инструментов ({len(item['trace'])})"):
        st.caption(f"Обращений к модели: {item['model_calls']} · Статус: {item['status']}")
        for call in item["trace"]:
            st.markdown(f"**{call['name']}** · {call['status']}")
            st.write("Аргументы")
            st.json(call["arguments"])
            st.write("Результат")
            st.json(call.get("result", {"error": call.get("error")}))


for item in st.session_state.chat:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        show_response(item)

question = st.chat_input("Задайте вопрос о данных") or example
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Агент анализирует данные…"):
            result = run_agent(question, data, st.session_state.history or None)
        show_response(result)
    st.session_state.history = result["history"]
    st.session_state.chat.append({"question": question, **result})
