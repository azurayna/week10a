from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import streamlit as st

st.set_page_config(page_title="My AI Chat", layout="wide")

API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
MAX_TOKENS = 512
CHAT_HISTORY_HEIGHT = 560
STREAM_DELAY_SECONDS = 0.03
REQUEST_TIMEOUT = (10, 120)

BASE_DIR = Path(__file__).resolve().parent
CHATS_DIR = BASE_DIR / "chats"
MEMORY_FILE = BASE_DIR / "memory.json"
JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


class ChatAPIError(RuntimeError):
    """Raised when the Hugging Face router returns an error."""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_storage() -> None:
    CHATS_DIR.mkdir(exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text("{}", encoding="utf-8")


def load_hf_token() -> str:
    try:
        return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        return ""


def load_json_file(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return fallback


def save_json_file(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_messages(raw_messages: list[dict[str, Any]] | Any) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    if not isinstance(raw_messages, list):
        return normalized

    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant", "system"} and content:
            normalized.append({"role": role, "content": content})
    return normalized


def generate_chat_title(messages: list[dict[str, str]], created_at: str) -> str:
    first_user_message = next(
        (message["content"] for message in messages if message["role"] == "user"),
        "",
    )
    if not first_user_message:
        created_label = format_timestamp(created_at)
        return f"New Chat ({created_label})"

    collapsed = " ".join(first_user_message.split())
    if len(collapsed) <= 40:
        return collapsed
    return f"{collapsed[:37].rstrip()}..."


def format_timestamp(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%b %d, %Y %I:%M %p")
    except ValueError:
        return timestamp


def build_chat_record(payload: dict[str, Any], fallback_chat_id: str) -> dict[str, Any]:
    chat_id = str(payload.get("chat_id") or fallback_chat_id)
    created_at = str(payload.get("created_at") or payload.get("updated_at") or now_iso())
    messages = normalize_messages(payload.get("messages", []))
    title = str(payload.get("title") or generate_chat_title(messages, created_at))
    updated_at = str(payload.get("updated_at") or created_at)
    return {
        "chat_id": chat_id,
        "title": title,
        "created_at": created_at,
        "updated_at": updated_at,
        "messages": messages,
    }


def load_chats_from_disk() -> dict[str, dict[str, Any]]:
    chats: dict[str, dict[str, Any]] = {}
    for path in sorted(CHATS_DIR.glob("*.json")):
        payload = load_json_file(path, {})
        if not isinstance(payload, dict):
            continue
        record = build_chat_record(payload, path.stem)
        chats[record["chat_id"]] = record
    return chats


def sorted_chat_records() -> list[dict[str, Any]]:
    chats = st.session_state.get("chats", {})
    return sorted(
        chats.values(),
        key=lambda chat: (chat.get("updated_at", ""), chat.get("created_at", "")),
        reverse=True,
    )


def load_memory_from_disk() -> dict[str, Any]:
    memory = load_json_file(MEMORY_FILE, {})
    return memory if isinstance(memory, dict) else {}


def save_memory_to_disk() -> None:
    save_json_file(MEMORY_FILE, st.session_state.memory)


def initialize_state() -> None:
    ensure_storage()
    if st.session_state.get("initialized"):
        return

    st.session_state.chats = load_chats_from_disk()
    st.session_state.memory = load_memory_from_disk()
    first_chat = next(iter(sorted_chat_records()), None)
    st.session_state.active_chat_id = first_chat["chat_id"] if first_chat else None
    st.session_state.initialized = True


def save_chat(chat: dict[str, Any]) -> None:
    chat_path = CHATS_DIR / f"{chat['chat_id']}.json"
    save_json_file(chat_path, chat)


def create_chat() -> dict[str, Any]:
    timestamp = now_iso()
    chat = {
        "chat_id": uuid.uuid4().hex,
        "title": f"New Chat ({format_timestamp(timestamp)})",
        "created_at": timestamp,
        "updated_at": timestamp,
        "messages": [],
    }
    st.session_state.chats[chat["chat_id"]] = chat
    st.session_state.active_chat_id = chat["chat_id"]
    save_chat(chat)
    return chat


def get_active_chat() -> dict[str, Any] | None:
    active_chat_id = st.session_state.get("active_chat_id")
    if active_chat_id and active_chat_id in st.session_state.chats:
        return st.session_state.chats[active_chat_id]
    return None


def ensure_active_chat() -> dict[str, Any]:
    active_chat = get_active_chat()
    if active_chat is not None:
        return active_chat
    return create_chat()


def append_message(chat_id: str, role: str, content: str) -> dict[str, Any]:
    chat = st.session_state.chats[chat_id]
    chat["messages"].append({"role": role, "content": content})
    chat["updated_at"] = now_iso()
    chat["title"] = generate_chat_title(chat["messages"], chat["created_at"])
    save_chat(chat)
    return chat


def delete_chat(chat_id: str) -> None:
    st.session_state.chats.pop(chat_id, None)
    chat_path = CHATS_DIR / f"{chat_id}.json"
    if chat_path.exists():
        chat_path.unlink()

    if st.session_state.get("active_chat_id") == chat_id:
        next_chat = next(iter(sorted_chat_records()), None)
        st.session_state.active_chat_id = next_chat["chat_id"] if next_chat else None


def build_system_prompt(memory: dict[str, Any]) -> str:
    prompt_lines = [
        "You are a helpful, accurate assistant in a Streamlit chat application.",
        "Use any saved user memory only when it is relevant to the current request.",
        "Do not invent personal details that are not present in the saved memory or the chat history.",
    ]
    if memory:
        prompt_lines.append("Saved user memory:")
        prompt_lines.append(json.dumps(memory, indent=2, ensure_ascii=False))
    return "\n".join(prompt_lines)


def build_chat_messages(messages: list[dict[str, str]], memory: dict[str, Any]) -> list[dict[str, str]]:
    api_messages = [{"role": "system", "content": build_system_prompt(memory)}]
    api_messages.extend(messages)
    return api_messages


def build_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def get_error_message(response: requests.Response) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = str(payload.get("error") or payload.get("message") or "").strip()
    except ValueError:
        detail = response.text.strip()

    if response.status_code == 401:
        base_message = "Invalid Hugging Face token. Update HF_TOKEN in .streamlit/secrets.toml."
    elif response.status_code == 429:
        base_message = "The Hugging Face Inference API rate limit was reached. Wait a moment and try again."
    elif 500 <= response.status_code < 600:
        base_message = "The Hugging Face router is temporarily unavailable. Try again shortly."
    else:
        base_message = f"API request failed with status {response.status_code}."

    return f"{base_message} {detail}".strip()


def request_chat_completion(
    messages: list[dict[str, str]],
    token: str,
    *,
    stream: bool = False,
) -> requests.Response:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "stream": stream,
    }

    try:
        response = requests.post(
            API_URL,
            headers=build_headers(token),
            json=payload,
            timeout=REQUEST_TIMEOUT,
            stream=stream,
        )
    except requests.RequestException as exc:
        raise ChatAPIError(f"Network error while contacting Hugging Face: {exc}") from exc

    if not response.ok:
        error_message = get_error_message(response)
        response.close()
        raise ChatAPIError(error_message)

    return response


def stream_chat_response(messages: list[dict[str, str]], token: str):
    with request_chat_completion(messages, token, stream=True) as response:
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue

            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break

            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue

            if isinstance(payload, dict) and payload.get("error"):
                raise ChatAPIError(str(payload["error"]))

            choices = payload.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            chunk = delta.get("content")
            if chunk:
                yield chunk
                time.sleep(STREAM_DELAY_SECONDS)


def request_text_response(messages: list[dict[str, str]], token: str) -> str:
    with request_chat_completion(messages, token, stream=False) as response:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ChatAPIError("The API returned an invalid JSON response.") from exc

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChatAPIError("The API returned an unexpected response format.") from exc

    return str(content).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()

    candidates = [cleaned]
    match = JSON_BLOCK_PATTERN.search(cleaned)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def deduplicate_list(values: list[Any]) -> list[Any]:
    unique_values: list[Any] = []
    seen: set[str] = set()
    for value in values:
        marker = json.dumps(value, sort_keys=True, ensure_ascii=False)
        if marker not in seen:
            seen.add(marker)
            unique_values.append(value)
    return unique_values


def merge_memory(existing: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    for key, value in updates.items():
        if value in ("", None, [], {}):
            continue

        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_memory(merged[key], value)
            continue

        if isinstance(value, list):
            previous = merged.get(key, [])
            if not isinstance(previous, list):
                previous = [previous]
            merged[key] = deduplicate_list(previous + value)
            continue

        merged[key] = value
    return merged


def extract_memory_from_message(user_message: str, token: str) -> dict[str, Any]:
    extraction_messages = [
        {
            "role": "system",
            "content": (
                "Extract stable personal traits or preferences from the user's message. "
                "Return only valid JSON. Use concise keys such as name, preferred_language, "
                "interests, communication_style, favorite_topics, goals, or location. "
                "If nothing useful is present, return {}."
            ),
        },
        {"role": "user", "content": user_message},
    ]

    try:
        extraction_response = request_text_response(extraction_messages, token)
    except ChatAPIError:
        return {}

    return extract_json_object(extraction_response)


def update_memory_from_message(user_message: str, token: str) -> None:
    extracted = extract_memory_from_message(user_message, token)
    if not extracted:
        return

    st.session_state.memory = merge_memory(st.session_state.memory, extracted)
    save_memory_to_disk()


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Chats")
        if st.button("New Chat", use_container_width=True):
            create_chat()
            st.rerun()

        chat_list = st.container(height=360, border=True)
        with chat_list:
            chats = sorted_chat_records()
            if not chats:
                st.info("No saved chats yet.")

            for chat in chats:
                is_active = chat["chat_id"] == st.session_state.get("active_chat_id")
                select_col, delete_col = st.columns([5, 1], vertical_alignment="center")
                if select_col.button(
                    chat["title"],
                    key=f"select_{chat['chat_id']}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state.active_chat_id = chat["chat_id"]
                    st.rerun()

                select_col.caption(format_timestamp(chat["updated_at"]))

                if delete_col.button(
                    "✕",
                    key=f"delete_{chat['chat_id']}",
                    use_container_width=True,
                ):
                    delete_chat(chat["chat_id"])
                    st.rerun()

        with st.expander("User Memory", expanded=True):
            if st.session_state.memory:
                st.json(st.session_state.memory)
            else:
                st.write("No saved memory yet.")

            if st.button("Clear Memory", use_container_width=True):
                st.session_state.memory = {}
                save_memory_to_disk()
                st.rerun()

        st.caption(f"Model: {MODEL_NAME}")


def render_chat_messages(messages: list[dict[str, str]]) -> None:
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def render_history_area(history_placeholder, messages: list[dict[str, str]]) -> None:
    with history_placeholder.container(height=CHAT_HISTORY_HEIGHT, border=True):
        if messages:
            render_chat_messages(messages)
        else:
            st.info("No messages yet. Start a new conversation to test the Hugging Face API connection.")


def run_chat_turn(user_prompt: str, token: str, history_placeholder) -> None:
    active_chat = ensure_active_chat()
    append_message(active_chat["chat_id"], "user", user_prompt)
    active_chat = get_active_chat()
    api_messages = build_chat_messages(active_chat["messages"], st.session_state.memory)

    with history_placeholder.container(height=CHAT_HISTORY_HEIGHT, border=True):
        render_chat_messages(active_chat["messages"])
        with st.chat_message("assistant"):
            placeholder = st.empty()
            assistant_response = ""

            try:
                for chunk in stream_chat_response(api_messages, token):
                    assistant_response += chunk
                    placeholder.markdown(assistant_response)
            except ChatAPIError as exc:
                placeholder.error(str(exc))
                return

            if not assistant_response.strip():
                placeholder.warning("The model returned an empty response.")
                return

    append_message(active_chat["chat_id"], "assistant", assistant_response)
    update_memory_from_message(user_prompt, token)
    st.rerun()


initialize_state()
hf_token = load_hf_token()

render_sidebar()

st.title("My AI Chat")
active_chat = get_active_chat()

if active_chat:
    st.caption(f"Active chat: {active_chat['title']}")
else:
    st.caption("Create a new chat from the sidebar or type a message below to start one.")

if not hf_token:
    st.error(
        "Missing Hugging Face token. Add HF_TOKEN to .streamlit/secrets.toml so the app can contact the Inference Router."
    )

history_placeholder = st.empty()
render_history_area(history_placeholder, active_chat["messages"] if active_chat else [])

user_prompt = st.chat_input(
    "Send a message",
    disabled=not bool(hf_token),
)

if user_prompt:
    run_chat_turn(user_prompt, hf_token, history_placeholder)
