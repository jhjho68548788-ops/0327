"""
OpenAI 챗봇 (Streamlit)

로컬: `.streamlit/secrets.toml.example` 를 참고해 `secrets.toml` 을 만든 뒤
  streamlit run streamlit_app.py

Streamlit Community Cloud: 대시보드 → 앱 → Settings → Secrets 에 TOML 로 키 등록
"""

from __future__ import annotations

import os

import streamlit as st
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

DEFAULT_MODEL = "gpt-4o-mini"


def _api_key() -> str | None:
    if hasattr(st, "secrets") and "OPENAI_API_KEY" in st.secrets:
        return str(st.secrets["OPENAI_API_KEY"]).strip() or None
    return (os.environ.get("OPENAI_API_KEY") or "").strip() or None


def _model_id() -> str:
    if hasattr(st, "secrets") and "OPENAI_MODEL" in st.secrets:
        return str(st.secrets["OPENAI_MODEL"]).strip() or DEFAULT_MODEL
    return (os.environ.get("OPENAI_MODEL") or "").strip() or DEFAULT_MODEL


def _system_prompt() -> str:
    if hasattr(st, "secrets") and "SYSTEM_PROMPT" in st.secrets:
        return str(st.secrets["SYSTEM_PROMPT"]).strip()
    return "당신은 친절하고 정확한 한국어 도우미입니다. 짧고 명확하게 답합니다."


def _optional_float(name: str, default: float | None) -> float | None:
    if hasattr(st, "secrets") and name in st.secrets:
        raw = str(st.secrets[name]).strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default
    env = os.environ.get(name)
    if env is not None and str(env).strip():
        try:
            return float(str(env).strip())
        except ValueError:
            return default
    return default


st.set_page_config(page_title="OpenAI 챗봇", page_icon="💬", layout="centered")
st.title("💬 OpenAI 챗봇")

if not _api_key():
    st.error(
        "API 키가 없습니다. 로컬에서는 `.streamlit/secrets.toml`에 `OPENAI_API_KEY`를 설정하거나 "
        "환경 변수 `OPENAI_API_KEY`를 설정하세요. "
        "Streamlit Cloud에서는 앱 **Secrets**에 동일 키를 등록하세요."
    )
    st.stop()

client = OpenAI(api_key=_api_key())
model = _model_id()
system_prompt = _system_prompt()
temperature = _optional_float("OPENAI_TEMPERATURE", 0.7)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": system_prompt}]

with st.sidebar:
    st.caption(f"모델: `{model}`")
    if temperature is not None:
        st.caption(f"온도: `{temperature}`")
    if st.button("대화 초기화"):
        st.session_state.messages = [{"role": "system", "content": system_prompt}]
        st.rerun()

# 시스템 메시지는 UI에 표시하지 않음
visible = [m for m in st.session_state.messages if m["role"] != "system"]
for msg in visible:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("메시지를 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        kwargs = {
            "model": model,
            "messages": st.session_state.messages,
            "stream": True,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature

        try:
            stream = client.chat.completions.create(**kwargs)
        except RateLimitError as e:
            st.error(f"요청 한도에 걸렸습니다. 잠시 후 다시 시도하세요.\n\n`{e}`")
            st.session_state.messages.pop()
            st.stop()
        except APIConnectionError as e:
            st.error(f"OpenAI 서버에 연결하지 못했습니다. 네트워크를 확인하세요.\n\n`{e}`")
            st.session_state.messages.pop()
            st.stop()
        except APIStatusError as e:
            st.error(f"API 오류: {e}")
            st.session_state.messages.pop()
            st.stop()

        def token_stream():
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content

        full = st.write_stream(token_stream())
        text = full if isinstance(full, str) else ""
        if text.strip():
            st.session_state.messages.append({"role": "assistant", "content": text})
