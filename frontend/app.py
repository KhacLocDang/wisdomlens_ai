import os
from datetime import datetime

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
BACKEND_TIMEOUT_SECONDS = int(os.getenv("BACKEND_TIMEOUT_SECONDS", "600"))

LANGUAGE_OPTIONS = {
    "Tiếng Việt": "vi",
    "English": "en",
}

PERSPECTIVES = {
    "buddhism": {"vi": "Phật giáo / Buddhism"},
    "western_philosophy": {"vi": "Triết học phương Tây / Western Philosophy"},
    "psychology": {"vi": "Tâm lý học / Psychology"},
    "christianity": {"vi": "Thiên Chúa giáo / Christianity"},
    "islam": {"vi": "Hồi giáo / Islam"},
    "eastern_philosophy": {"vi": "Triết học phương Đông / Eastern Philosophy"},
    "natural_science": {"vi": "Khoa học tự nhiên / Natural Science"},
    "literature": {"vi": "Văn học / Literature"},
    "art": {"vi": "Nghệ thuật / Art"},
    "music": {"vi": "Âm nhạc / Music"},
}
TOPIC_LABELS = {key: value["vi"] for key, value in PERSPECTIVES.items()}
TOPIC_LABELS["other"] = "Khác / Other"

CONCISENESS_OPTIONS = {
    "Ngắn gọn / Brief (1–2 câu)": "brief",
    "Vừa phải / Balanced (2–4 câu)": "balanced",
    "Chi tiết / Detailed (4–7 câu)": "detailed",
}


def render_rag_sources(data: dict) -> None:
    rag_sources = data.get("rag_sources") or []
    if not rag_sources:
        return

    st.subheader("Nguồn RAG")
    for source in rag_sources:
        chunk_id = source.get("chunk_id", "?")
        document_id = source.get("document_id", "?")
        title = source.get("title") or "Unknown"
        category = source.get("category") or "Unknown"
        chunk_index = source.get("chunk_index")
        score = source.get("score")

        label_parts = [f"Chunk #{chunk_id}", f"Document #{document_id}", title]
        if isinstance(chunk_index, int):
            label_parts.append(f"Index {chunk_index}")
        if isinstance(score, (int, float)):
            label_parts.append(f"Score {score:.4f}")

        with st.expander(" / ".join(label_parts), expanded=False):
            st.write(f"Category: {category}")
            if source.get("author"):
                st.write(f"Author: {source['author']}")
            if source.get("source_url"):
                st.write(f"Source URL: {source['source_url']}")
            if source.get("embedding_model"):
                st.caption(f"Embedding model: {source['embedding_model']}")
            metadata = source.get("metadata")
            if metadata:
                st.markdown("**Metadata**")
                st.json(metadata)


def assemble_tts_text(data: dict, include_question: bool = True) -> str:
    parts = []
    question = data.get("question")
    if include_question and question and question.strip():
        parts.append(f"Câu hỏi: {question.strip()}")

    if data.get("answer_type") == "manual_research" and data.get("manual_sections"):
        field_labels = {
            key: value["vi"] for key, value in PERSPECTIVES.items()
        }
        manual_sections = data.get("manual_sections") or []
        field_order = data.get("manual_fields") or list(
            dict.fromkeys(section.get("field_key") for section in manual_sections)
        )
        for field_key in field_order:
            field_sections = [
                section for section in manual_sections
                if section.get("field_key") == field_key and (section.get("response") or "").strip()
            ]
            if not field_sections:
                continue
            field_label = field_labels.get(field_key, field_key.replace("_", " ").title())
            parts.append(f"Góc nhìn {field_label}:")
            for section in field_sections:
                title = section.get("title") or section.get("key", "")
                parts.append(f"{title}: {section['response'].strip()}")
        return "\n\n".join(parts)

    summary = data.get("summary")
    if data.get("answer_type") == "manual_answer":
        if summary and summary.strip():
            parts.append(f"Câu trả lời: {summary.strip()}")
        return "\n\n".join(parts)

    if summary and summary.strip():
        parts.append(f"Tóm tắt: {summary.strip()}")

    perspectives = data.get("perspectives") or {}
    if not perspectives:
        perspectives = {
            "buddhism": data.get("buddhism"),
            "western_philosophy": data.get("western_philosophy"),
            "psychology": data.get("psychology"),
        }

    perspective_labels = {
        key: value["vi"].split(" / ")[0] for key, value in PERSPECTIVES.items()
    }

    for p_id, p_content in perspectives.items():
        if p_content and p_content.strip():
            label = perspective_labels.get(p_id, p_id.replace("_", " ").title())
            parts.append(f"Góc nhìn {label}: {p_content.strip()}")

    similarities = data.get("similarities")
    if similarities and similarities.strip():
        parts.append(f"Điểm tương đồng: {similarities.strip()}")

    differences = data.get("differences")
    if differences and differences.strip():
        parts.append(f"Điểm khác biệt: {differences.strip()}")

    return "\n\n".join(parts)


def render_answer(data: dict, key_prefix: str = "ans") -> None:
    generation_warning = data.get("generation_warning")
    if generation_warning:
        st.warning(generation_warning)

    summary = data.get("summary")
    if summary and summary.strip():
        heading = "Câu trả lời" if data.get("answer_type") == "manual_answer" else "Tóm tắt / Summary"
        st.subheader(heading)
        st.write(summary)

    perspectives = data.get("perspectives") or {}
    if not perspectives:
        perspectives = {
            "buddhism": data.get("buddhism"),
            "western_philosophy": data.get("western_philosophy"),
            "psychology": data.get("psychology"),
        }

    perspective_labels = {
        key: value["vi"] for key, value in PERSPECTIVES.items()
    }

    if data.get("answer_type") == "manual_research" and data.get("manual_sections"):
        manual_sections = data.get("manual_sections") or []
        field_order = data.get("manual_fields") or list(
            dict.fromkeys(section.get("field_key") for section in manual_sections)
        )
        for field_key in field_order:
            field_sections = [section for section in manual_sections if section.get("field_key") == field_key]
            if not field_sections:
                continue
            label = perspective_labels.get(field_key, field_key.replace("_", " ").title())
            st.subheader(label)
            for section in field_sections:
                response_text = (section.get("response") or "").strip()
                if response_text:
                    st.markdown(f"**{section.get('title') or section.get('key', '')}**")
                    st.write(response_text)
    else:
        perspectives = data.get("perspectives") or {}
        if not perspectives:
            perspectives = {
                "buddhism": data.get("buddhism"),
                "western_philosophy": data.get("western_philosophy"),
                "psychology": data.get("psychology"),
            }

        for p_id, p_content in perspectives.items():
            if p_content and p_content.strip():
                label = perspective_labels.get(p_id, p_id.replace("_", " ").title())
                st.subheader(label)
                st.write(p_content)

        similarities = data.get("similarities")
        if similarities and similarities.strip():
            st.subheader("Điểm tương đồng / Similarities")
            st.write(similarities)

        differences = data.get("differences")
        if differences and differences.strip():
            st.subheader("Điểm khác biệt / Differences")
            st.write(differences)

    refs = data.get("references") or []
    if refs:
        st.subheader("Tài liệu tham khảo / References")
        for ref in refs:
            st.markdown(f"- {ref}")

    render_rag_sources(data)

    # Text-to-Speech (TTS) Control Section
    st.divider()
    with st.expander("🔊 Đọc câu trả lời (Text-to-Speech / Read Aloud)", expanded=False):
        tts_provider = st.selectbox(
            "Nhà cung cấp giọng đọc / TTS provider",
            ["gemini", "openai"],
            format_func=lambda provider: {
                "gemini": "Google Gemini",
                "openai": "OpenAI Realtime",
            }[provider],
            key=f"{key_prefix}_tts_provider",
        )
        st.caption("Giọng đọc được tạo bởi AI.")
        tts_project_id = None
        if tts_provider == "openai":
            tts_projects = load_tts_projects("openai")
            project_name_counts = {}
            for project in tts_projects:
                project_name_counts[project["name"]] = (
                    project_name_counts.get(project["name"], 0) + 1
                )
            project_labels = {
                (
                    f"{project['name']} ({project['id']})"
                    if project_name_counts[project["name"]] > 1
                    else project["name"]
                ): project["id"]
                for project in tts_projects
            }
            project_map = {
                label: project_id
                for label, project_id in project_labels.items()
            } if tts_projects else {"Default Project": "default"}
            default_project_name = next(
                (
                    (
                        f"{project['name']} ({project['id']})"
                        if project_name_counts[project["name"]] > 1
                        else project["name"]
                    )
                    for project in tts_projects
                    if project.get("is_default")
                ),
                list(project_map.keys())[0],
            )
            default_project_index = list(project_map.keys()).index(default_project_name)
            selected_project_name = st.selectbox(
                "OpenAI Project",
                list(project_map.keys()),
                index=default_project_index,
                key=f"{key_prefix}_openai_tts_project",
            )
            tts_project_id = project_map[selected_project_name]
        tts_content_option = st.radio(
            "Nội dung đọc",
            ["Câu hỏi và câu trả lời", "Chỉ câu trả lời"],
            horizontal=True,
            key=f"{key_prefix}_tts_content",
            help="Khi chọn chỉ câu trả lời, câu hỏi sẽ không được gửi đến dịch vụ TTS.",
        )
        include_question_in_tts = tts_content_option == "Câu hỏi và câu trả lời"

        tts_col_voice, tts_col_model, tts_col_action = st.columns([2, 2, 1])

        tts_voices = load_tts_voices(tts_provider)
        voice_map = {
            f"{v['name']} - {v.get('description', '')}": v["id"]
            for v in tts_voices
        } if tts_voices else {}

        tts_models = load_tts_models(tts_provider)
        model_map = {
            m.get("display_name", m["id"]): m["id"]
            for m in tts_models
        } if tts_models else {}

        if not voice_map:
            st.error(f"Không tải được danh sách giọng đọc của {tts_provider}.")
            fallback_voice = "marin" if tts_provider == "openai" else "Aoede"
            voice_map = {fallback_voice: fallback_voice}
        if not model_map:
            st.error(f"Không tải được danh sách model của {tts_provider}.")
            fallback_model = (
                "gpt-realtime-2.1-mini"
                if tts_provider == "openai"
                else "gemini-2.5-flash-preview-tts"
            )
            model_map = {fallback_model: fallback_model}

        with tts_col_voice:
            selected_v_label = st.selectbox(
                "Giọng đọc / Voice",
                list(voice_map.keys()),
                key=f"{key_prefix}_{tts_provider}_voice",
            )
            chosen_voice = voice_map[selected_v_label]

        with tts_col_model:
            selected_m_label = st.selectbox(
                "TTS Model",
                list(model_map.keys()),
                key=f"{key_prefix}_{tts_provider}_model",
            )
            chosen_model = model_map[selected_m_label]

        with tts_col_action:
            st.write("")
            st.write("")
            read_clicked = st.button("🔊 Đọc / Read Aloud", key=f"{key_prefix}_read_btn")

        if read_clicked:
            text_to_speak = assemble_tts_text(data, include_question=include_question_in_tts)
            if not text_to_speak.strip():
                st.warning("Không có nội dung văn bản để đọc.")
            else:
                with st.spinner(f"Đang tạo giọng nói qua {tts_provider} TTS..."):
                    try:
                        tts_res = requests.post(
                            f"{BACKEND_URL}/tts/synthesize",
                            json={
                                "text": text_to_speak,
                                "provider": tts_provider,
                                "project_id": tts_project_id,
                                "voice": chosen_voice,
                                "model": chosen_model,
                                "language": data.get("language", "vi"),
                            },
                            timeout=360,
                        )
                        if tts_res.status_code == 200:
                            st.session_state[f"{key_prefix}_audio_data"] = tts_res.content
                        else:
                            show_backend_error(tts_res, "Không thể tổng hợp giọng nói.")
                    except requests.exceptions.RequestException as exc:
                        st.error(f"Lỗi kết nối TTS: {exc}")

        inquiry_id = data.get("id")
        if inquiry_id is not None:
            if data.get("audio_available"):
                saved_provider = data.get("audio_provider")
                saved_project_name = data.get("audio_project_name")
                if saved_provider:
                    project_caption = (
                        f" · Project: {saved_project_name}"
                        if saved_project_name
                        else ""
                    )
                    st.caption(
                        f"Audio đã lưu được tạo bằng {saved_provider}{project_caption}."
                    )
                play_col, delete_col = st.columns(2)
                with play_col:
                    if st.button("▶️ Phát audio đã lưu", key=f"{key_prefix}_play_saved"):
                        try:
                            saved_audio = requests.get(
                                f"{BACKEND_URL}/inquiries/{inquiry_id}/audio",
                                timeout=30,
                            )
                            saved_audio.raise_for_status()
                            st.session_state[f"{key_prefix}_saved_audio_data"] = saved_audio.content
                        except requests.exceptions.RequestException as exc:
                            st.error(f"Không thể tải audio đã lưu: {exc}")

                confirm_delete_key = f"{key_prefix}_confirm_delete_audio"
                with delete_col:
                    if st.button("🗑️ Xóa audio", key=f"{key_prefix}_delete_audio"):
                        st.session_state[confirm_delete_key] = True

                if st.session_state.get(confirm_delete_key):
                    st.warning("Bạn có chắc muốn xóa audio đã lưu cho câu trả lời này?")
                    confirm_col, cancel_col = st.columns(2)
                    with confirm_col:
                        confirm_delete = st.button(
                            "Xác nhận xóa audio",
                            key=f"{key_prefix}_confirm_delete_audio_btn",
                        )
                    with cancel_col:
                        cancel_delete = st.button(
                            "Hủy",
                            key=f"{key_prefix}_cancel_delete_audio_btn",
                        )

                    if confirm_delete:
                        try:
                            delete_response = requests.delete(
                                f"{BACKEND_URL}/inquiries/{inquiry_id}/audio",
                                timeout=30,
                            )
                            if delete_response.status_code == 200:
                                data["audio_available"] = False
                                data["audio_filename"] = None
                                st.session_state.pop(f"{key_prefix}_saved_audio_data", None)
                                st.session_state.pop(confirm_delete_key, None)
                                st.success("Đã xóa audio đã lưu.")
                            else:
                                show_backend_error(delete_response, "Không thể xóa audio.")
                        except requests.exceptions.RequestException as exc:
                            st.error(f"Lỗi kết nối khi xóa audio: {exc}")
                    elif cancel_delete:
                        st.session_state.pop(confirm_delete_key, None)

                if (
                    data.get("audio_available")
                    and f"{key_prefix}_saved_audio_data" in st.session_state
                ):
                    st.audio(st.session_state[f"{key_prefix}_saved_audio_data"], format="audio/wav")
            if not data.get("audio_available"):
                save_clicked = st.button("💾 Lưu audio cho câu trả lời", key=f"{key_prefix}_save_audio")
                if save_clicked:
                    text_to_speak = assemble_tts_text(data, include_question=include_question_in_tts)
                    if not text_to_speak.strip():
                        st.warning("Không có nội dung văn bản để đọc để lưu.")
                    else:
                        try:
                            save_res = requests.post(
                                f"{BACKEND_URL}/inquiries/{inquiry_id}/audio",
                                json={
                                    "text": text_to_speak,
                                    "provider": tts_provider,
                                    "project_id": tts_project_id,
                                    "voice": chosen_voice,
                                    "model": chosen_model,
                                    "language": data.get("language", "vi"),
                                },
                                timeout=360,
                            )
                            if save_res.status_code == 200:
                                st.success("Đã lưu audio cho câu trả lời này.")
                                save_payload = save_res.json()
                                data["audio_available"] = True
                                data["audio_filename"] = save_payload.get("audio_filename")
                                data["audio_project_id"] = save_payload.get("audio_project_id")
                                data["audio_project_name"] = save_payload.get("audio_project_name")
                            else:
                                show_backend_error(save_res, "Không thể lưu audio.")
                        except requests.exceptions.RequestException as exc:
                            st.error(f"Lỗi khi lưu audio: {exc}")

        if f"{key_prefix}_audio_data" in st.session_state:
            st.audio(st.session_state[f"{key_prefix}_audio_data"], format="audio/wav")

    # Answer Edit Section (only when inquiry has been saved to DB and has an ID)
    inquiry_id = data.get("id")
    if inquiry_id is not None:
        st.divider()
        with st.expander("✏️ Chỉnh sửa câu trả lời (Edit Answer)", expanded=False):
            st.caption(
                "Bạn có thể hiệu chỉnh trực tiếp câu trả lời hoặc phân nhánh tạo bản mới "
                "(vẫn giữ nguyên câu trả lời gốc để tham chiếu)."
            )

            current_summary = data.get("summary") or ""
            edit_summary = st.text_area(
                "Tóm tắt / Summary",
                value=current_summary,
                height=130,
                key=f"{key_prefix}_edit_summary",
            )

            current_perspectives = data.get("perspectives") or {}
            if not current_perspectives:
                current_perspectives = {
                    k: data.get(k)
                    for k in ["buddhism", "western_philosophy", "psychology"]
                    if data.get(k)
                }

            all_p_keys = list(
                dict.fromkeys(
                    list(current_perspectives.keys()) + list(PERSPECTIVES.keys())
                )
            )
            edited_perspectives: dict[str, str] = {}

            st.markdown("**Các góc nhìn / Perspectives:**")
            p_cols = st.columns(2)
            for idx, p_key in enumerate(all_p_keys):
                p_label = PERSPECTIVES.get(p_key, {}).get("vi", p_key.replace("_", " ").title())
                col = p_cols[idx % 2]
                with col:
                    val = current_perspectives.get(p_key) or ""
                    new_val = st.text_area(
                        f"Góc nhìn: {p_label}",
                        value=val,
                        height=110,
                        key=f"{key_prefix}_edit_p_{p_key}",
                    )
                    if new_val.strip():
                        edited_perspectives[p_key] = new_val.strip()

            c_sim, c_diff = st.columns(2)
            with c_sim:
                edit_similarities = st.text_area(
                    "Điểm tương đồng / Similarities",
                    value=data.get("similarities") or "",
                    height=100,
                    key=f"{key_prefix}_edit_sim",
                )
            with c_diff:
                edit_differences = st.text_area(
                    "Điểm khác biệt / Differences",
                    value=data.get("differences") or "",
                    height=100,
                    key=f"{key_prefix}_edit_diff",
                )

            current_refs = data.get("references") or []
            refs_text_val = "\n".join(current_refs)
            edit_refs_raw = st.text_area(
                "Tài liệu tham khảo / References (mỗi nguồn một dòng)",
                value=refs_text_val,
                height=90,
                key=f"{key_prefix}_edit_refs",
            )
            edit_refs = [line.strip() for line in edit_refs_raw.splitlines() if line.strip()]

            edit_mode = st.radio(
                "Cách lưu chỉnh sửa:",
                options=[
                    "Ghi đè trực tiếp vào bản ghi này (Update in-place)",
                    "Tạo bản ghi mới (Fork as new revision - giữ nguyên bản gốc)",
                ],
                index=0,
                key=f"{key_prefix}_edit_mode",
            )

            if st.button("💾 Lưu chỉnh sửa", key=f"{key_prefix}_save_edit_btn", type="primary"):
                if not edit_summary.strip():
                    st.warning("Tóm tắt không được để trống.")
                else:
                    payload = {
                        "summary": edit_summary.strip(),
                        "perspectives": edited_perspectives,
                        "similarities": edit_similarities.strip(),
                        "differences": edit_differences.strip(),
                        "references": edit_refs,
                    }
                    is_fork = "Tạo bản ghi mới" in edit_mode
                    endpoint = f"{BACKEND_URL}/inquiries/{inquiry_id}/fork" if is_fork else f"{BACKEND_URL}/inquiries/{inquiry_id}"
                    method = requests.post if is_fork else requests.put

                    try:
                        res = method(endpoint, json=payload, timeout=30)
                        if res.status_code == 200:
                            saved_detail = res.json()
                            if is_fork:
                                st.success(f"Đã tạo bản ghi mới #{saved_detail['id']} (sửa từ #{inquiry_id})!")
                            else:
                                st.success(f"Đã cập nhật bản ghi #{inquiry_id} thành công!")
                            st.rerun()
                        else:
                            show_backend_error(res, "Không thể lưu chỉnh sửa.")
                    except requests.exceptions.RequestException as exc:
                        st.error(f"Lỗi kết nối khi lưu: {exc}")



def show_backend_error(response: requests.Response | None, fallback: str) -> None:
    if response is not None:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text or fallback
        st.error(f"Backend error ({response.status_code}): {detail}")
    else:
        st.error(fallback)


def format_inquiry_label(item: dict) -> str:
    created_raw = item.get("created_at", "")
    try:
        created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        created_text = created.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        created_text = created_raw[:16]

    question = item.get("question", "")
    if len(question) > 80:
        question = question[:77] + "..."

    lang = item.get("language", "vi").upper()
    parent_tag = f" 🌿(sửa từ #{item['parent_id']})" if item.get("parent_id") else ""
    return f"#{item['id']}{parent_tag} [{lang}] - {question} ({created_text})"


def format_document_label(item: dict) -> str:
    created_raw = item.get("created_at", "")
    try:
        created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        created_text = created.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        created_text = created_raw[:16]

    title = item.get("title", "<No title>")
    return f"#{item['id']} - {title} ({created_text})"


@st.cache_data(ttl=600)
def load_providers() -> list[str]:
    try:
        response = requests.get(f"{BACKEND_URL}/providers", timeout=20)
        response.raise_for_status()
        return response.json()
    except Exception:
        return ["gemini", "claude", "openai"]


@st.cache_data(ttl=600)
def load_models(provider: str | None = None) -> list[dict]:
    params = {"provider": provider} if provider else {}
    response = requests.get(f"{BACKEND_URL}/models", params=params, timeout=20)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=600)
def load_tts_models(provider: str = "gemini") -> list[dict]:
    try:
        response = requests.get(
            f"{BACKEND_URL}/tts/models",
            params={"provider": provider},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()
    except Exception:
        if provider == "openai":
            return [
                {
                    "id": "gpt-realtime-2.1-mini",
                    "display_name": "OpenAI Realtime 2.1 Mini",
                }
            ]
        return [
            {
                "id": "gemini-2.5-flash-preview-tts",
                "display_name": "Gemini (gemini-2.5-flash-preview-tts)",
            }
        ]


@st.cache_data(ttl=600)
def load_tts_projects(provider: str = "openai") -> list[dict]:
    try:
        response = requests.get(
            f"{BACKEND_URL}/tts/projects",
            params={"provider": provider},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()
    except Exception:
        return [{"id": "default", "name": "Default Project"}]


@st.cache_data(ttl=600)
def load_tts_voices(provider: str = "gemini") -> list[dict]:
    try:
        response = requests.get(
            f"{BACKEND_URL}/tts/voices",
            params={"provider": provider},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()
    except Exception:
        if provider == "openai":
            return [
                {"id": voice, "name": voice, "description": "OpenAI Realtime voice"}
                for voice in (
                    "marin",
                    "alloy",
                    "ash",
                    "ballad",
                    "cedar",
                    "coral",
                    "echo",
                    "sage",
                    "shimmer",
                    "verse",
                )
            ]
        return [
            {"id": "Aoede", "name": "Aoede", "description": "Expressive & Melodic (Nữ)"},
            {"id": "Kore", "name": "Kore", "description": "Warm & Natural (Nữ)"},
            {"id": "Puck", "name": "Puck", "description": "Neutral & Clear (Nam)"},
            {"id": "Charon", "name": "Charon", "description": "Deep & Steady (Nam)"},
            {"id": "Fenrir", "name": "Fenrir", "description": "Authoritative & Resonant (Nam)"},
        ]


@st.cache_data(ttl=600)
def load_documents() -> list[dict]:
    response = requests.get(f"{BACKEND_URL}/rag/documents", timeout=20)
    response.raise_for_status()
    return response.json()


def load_document_chunks(document_id: int) -> list[dict]:
    response = requests.get(f"{BACKEND_URL}/rag/documents/{document_id}/chunks", timeout=20)
    response.raise_for_status()
    return response.json()


def load_retrieve_results(query: str, limit: int) -> list[dict]:
    response = requests.get(
        f"{BACKEND_URL}/rag/retrieve",
        params={"q": query, "limit": limit},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=600)
def load_manual_research_config() -> dict:
    response = requests.get(f"{BACKEND_URL}/manual-research/config", timeout=20)
    response.raise_for_status()
    return response.json()


def build_manual_research_prompt(
    question: str,
    language: str,
    system_prompt: str,
) -> str:
    language_name = "Tiếng Việt" if language == "vi" else "English"
    return (
        f"{system_prompt.strip()}\n\n"
        "---\n\n"
        f"Câu hỏi nghiên cứu: {question.strip()}\n"
        f"Ngôn ngữ trả lời: {language_name}.\n"
        "Hãy trả lời thành một nội dung hoàn chỉnh. Nếu câu hỏi yêu cầu nhiều góc nhìn, "
        "hãy phân biệt rõ các góc nhìn trong cùng câu trả lời."
    )


def render_manual_research_tab() -> None:
    st.header("Nghiên cứu AI thủ công")
    try:
        config = load_manual_research_config()
    except requests.exceptions.RequestException as exc:
        st.error(f"Không thể tải cấu hình nghiên cứu: {exc}")
        return

    question = st.text_area(
        "Câu hỏi nghiên cứu",
        placeholder="Nhập câu hỏi cần nghiên cứu. Bạn có thể yêu cầu AI bên ngoài phân tích qua nhiều góc nhìn. (Lưu ý hạn chế dùng các AI review lẫn nhau nếu chế độ thu thập dữ liệu để train model AI được bật, vì sẽ vướng vào điểm mơ hồ không được dùng Output để train model cạnh tranh vv...)",
        height=100,
        key="manual_research_question",
    )
    language_label = st.selectbox(
        "Ngôn ngữ câu trả lời",
        list(LANGUAGE_OPTIONS),
        key="manual_research_language_label",
    )
    language = LANGUAGE_OPTIONS[language_label]

    topic_options = config.get("topics", [])
    topic_labels = {topic["key"]: topic["label"] for topic in topic_options}
    selected_topics = st.multiselect(
        "Nhãn chủ đề (không bắt buộc)",
        options=list(topic_labels),
        format_func=lambda key: topic_labels[key],
        key="manual_research_topics",
    )

    system_prompt = st.text_area(
        "System Prompt / Hướng dẫn chung",
        value=config["system_prompt"],
        height=150,
        key="manual_research_system_prompt",
    )
    st.caption("Copy hướng dẫn chung này vào phần hướng dẫn hoặc gửi làm tin nhắn đầu tiên trong AI bên ngoài bạn chọn.")
    st.code(system_prompt, language=None)

    if question.strip():
        combined_prompt = build_manual_research_prompt(
            question,
            language,
            system_prompt,
        )
        st.subheader("Prompt hoàn chỉnh gửi AI bên ngoài")
        st.caption("Copy toàn bộ prompt này vào AI bên ngoài bạn chọn; prompt đã bao gồm System Prompt và câu hỏi.")
        st.code(combined_prompt, language=None)

    answer_text = st.text_area(
        "Câu trả lời từ AI bên ngoài",
        placeholder="Dán toàn bộ câu trả lời vào đây...",
        height=280,
        key="manual_research_answer",
    )

    source_col, model_col = st.columns(2)
    with source_col:
        ai_source = st.text_input(
            "Nguồn AI bên ngoài",
            placeholder="Ví dụ: ChatGPT, Claude, Gemini",
            key="manual_research_ai_source",
        )
    with model_col:
        model = st.text_input(
            "Model name",
            placeholder="Ví dụ: GPT-5, Claude Sonnet, Gemini 2.5 Flash",
            key="manual_research_model",
        )

    if st.button("Lưu thành Answer", type="primary", key="save_manual_research"):
        if not question.strip():
            st.warning("Bạn cần nhập câu hỏi nghiên cứu.")
        elif not answer_text.strip():
            st.warning("Bạn cần dán câu trả lời từ AI bên ngoài.")
        elif not ai_source.strip() or not model.strip():
            st.warning("Bạn cần nhập AI source và model name.")
        else:
            try:
                response = requests.post(
                    f"{BACKEND_URL}/manual-research",
                    json={
                        "question": question.strip(),
                        "answer": answer_text.strip(),
                        "language": language,
                        "ai_source": ai_source.strip(),
                        "model": model.strip(),
                        "topics": selected_topics,
                    },
                    timeout=30,
                )
                if response.status_code == 200:
                    st.session_state["latest_manual_research_answer"] = response.json()
                    st.success(f"Đã lưu Answer #{response.json()['id']}.")
                else:
                    show_backend_error(response, "Không thể lưu nghiên cứu AI thủ công.")
            except requests.exceptions.RequestException as exc:
                st.error(f"Lỗi kết nối khi lưu Answer: {exc}")

    saved_answer = st.session_state.get("latest_manual_research_answer")
    if saved_answer:
        st.divider()
        st.subheader(f"Answer #{saved_answer['id']} vừa lưu")
        st.caption("Answer này cũng đã có trong tab Lịch sử.")
        saved_topics = saved_answer.get("topics") or []
        if saved_topics:
            saved_topic_labels = [topic_labels.get(topic, topic) for topic in saved_topics]
            st.caption("Nhãn chủ đề: " + ", ".join(saved_topic_labels))
        render_answer(saved_answer, key_prefix=f"manual_{saved_answer['id']}")


def refresh_missing_embeddings(document_id: int | None = None, limit: int | None = None) -> dict:
    params = {}
    if document_id is not None and document_id > 0:
        params["document_id"] = document_id
    if limit is not None and limit > 0:
        params["limit"] = limit
    response = requests.post(
        f"{BACKEND_URL}/rag/embeddings/refresh",
        params=params,
        timeout=BACKEND_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def load_all_prompts() -> list[dict]:
    response = requests.get(f"{BACKEND_URL}/prompts", timeout=20)
    response.raise_for_status()
    return response.json()


def update_prompt_text(key: str, custom_text: str | None) -> dict:
    response = requests.put(
        f"{BACKEND_URL}/prompts/{key}",
        json={"custom_prompt": custom_text},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def restore_prompt_default(key: str) -> dict:
    response = requests.post(
        f"{BACKEND_URL}/prompts/{key}/restore",
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def render_prompt_management_tab() -> None:
    st.header("Quản lý Prompt & Phản biện AI")
    st.caption(
        "Xem, tùy biến và khôi phục các System Prompt của hệ thống. "
        "Bao gồm template phản biện độc lập để tự sao chép khi thẩm định câu trả lời."
    )
    st.info(
        "🔒 **Ghi chú phân quyền**: Hiện tại hệ thống hoạt động ở chế độ cá nhân (đơn người dùng). "
        "Khi bổ sung tính năng tài khoản và phân quyền người dùng trong tương lai, "
        "tab và API Quản lý Prompt này sẽ chỉ dành riêng cho tài khoản Quản trị viên (Admin)."
    )

    try:
        prompts = load_all_prompts()
    except requests.exceptions.RequestException as exc:
        st.error(f"Không thể kết nối đến backend để tải danh sách prompt: {exc}")
        return

    # Group by category
    categories: dict[str, list[dict]] = {}
    for p in prompts:
        cat = p.get("category", "Khác")
        categories.setdefault(cat, []).append(p)

    for cat_name, cat_prompts in categories.items():
        st.subheader(f"📂 Nhóm: {cat_name}")
        for p in cat_prompts:
            key = p["key"]
            is_custom = p.get("is_customized", False)
            status_text = "🟢 Đang dùng bản tùy biến" if is_custom else "🔵 Đang dùng mặc định gốc"

            with st.container():
                st.markdown(f"#### {p['name']} ({status_text})")
                st.caption(f"Khóa định danh: `{key}`")
                if p.get("description"):
                    st.write(p["description"])

                if key == "critique_template":
                    st.markdown("**📋 Hướng dẫn sử dụng Template phản biện:**")
                    st.markdown(
                        "- Copy template bên dưới sang AI bạn muốn dùng để đánh giá (cùng model hoặc Claude, ChatGPT, Gemini,...).\n"
                        "- Thay thế `{{QUESTION}}` bằng câu hỏi ban đầu và `{{AI_ANSWER}}` bằng câu trả lời cần thẩm định.\n"
                        "- *Lưu ý: Hệ thống không tự động gọi AI phản biện để tránh phát sinh chi phí và bảo đảm quyền chủ động của bạn.*"
                    )

                text_area_key = f"prompt_input_{key}"
                edited_text = st.text_area(
                    "Nội dung prompt đang hiệu lực:",
                    value=p.get("effective_prompt", ""),
                    height=200,
                    key=text_area_key,
                )

                col_save, col_restore, col_space = st.columns([1.5, 2, 4])
                with col_save:
                    if st.button("💾 Lưu thay đổi", key=f"btn_save_{key}"):
                        try:
                            update_prompt_text(key, edited_text)
                            st.success(f"Đã lưu tùy biến cho prompt '{p['name']}'.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Lỗi khi lưu prompt: {exc}")

                with col_restore:
                    if st.button("🔄 Khôi phục mặc định", key=f"btn_restore_{key}", disabled=not is_custom):
                        try:
                            restore_prompt_default(key)
                            st.success(f"Đã khôi phục prompt '{p['name']}' về mặc định gốc.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Lỗi khi khôi phục prompt: {exc}")

                with st.expander(f"👁️ Xem nội dung mặc định gốc của '{p['name']}'", expanded=False):
                    st.code(p.get("default_prompt", ""), language=None)

                st.divider()


st.set_page_config(page_title="WisdomLens AI", page_icon="🧠", layout="wide")

st.title("WisdomLens AI")
st.markdown(
    "Khám phá câu hỏi cuộc sống qua Phật giáo, Triết học phương Tây và tâm lý học,... "
    "Góc nhìn có cấu trúc, không phải tư vấn cá nhân hay trị liệu."
)

tab_ask, tab_history, tab_manual_research, tab_prompts, tab_retrieve, tab_documents = st.tabs(
    ["Hỏi", "Lịch sử", "Nghiên cứu AI thủ công", "Quản lý Prompt", "Semantic Retrieval", "Tài liệu"]
)

with tab_ask:
    col_lang, col_provider, col_model = st.columns(3)

    with col_lang:
        selected_lang_label = st.selectbox(
            "Ngôn ngữ trả lời",
            list(LANGUAGE_OPTIONS.keys()),
        )
        language = LANGUAGE_OPTIONS[selected_lang_label]

    with col_provider:
        available_providers = load_providers()
        provider_display_names = {
            "gemini": "Google Gemini",
            "claude": "Anthropic Claude",
            "openai": "OpenAI GPT",
        }
        selected_provider_label = st.selectbox(
            "Nhà cung cấp AI",
            [provider_display_names.get(p, p.title()) for p in available_providers],
            index=0,
        )
        # Reverse map display name back to provider ID
        rev_provider_map = {
            provider_display_names.get(p, p.title()): p for p in available_providers
        }
        selected_provider = rev_provider_map[selected_provider_label]

    model_id = None
    claude_max_tokens = None
    selected_model_info = {}
    with col_model:
        try:
            models = load_models(provider=selected_provider)
            if models:
                model_labels = {
                    f"{m.get('display_name') or m['id']} ({m['id']})": m["id"]
                    for m in models
                }
                default_index = 0
                for i, mid in enumerate(model_labels.values()):
                    if mid in ("gemini-2.5-flash", "gemini-3.5-flash", "claude-3-5-haiku-20241022", "gpt-4o-mini"):
                        default_index = i
                        break
                selected_model_label = st.selectbox(
                    "Model",
                    list(model_labels.keys()),
                    index=default_index,
                )
                model_id = model_labels[selected_model_label]
                selected_model_info = next(
                    (item for item in models if item["id"] == model_id),
                    {},
                )
            else:
                st.warning("No models available.")
        except requests.exceptions.RequestException:
            st.warning("Could not load models, backend default will be used.")

    if selected_provider == "claude":
        max_token_limit = int(selected_model_info.get("max_output_tokens") or 8192)
        default_max_tokens = min(
            int(selected_model_info.get("default_max_tokens") or 8192),
            max_token_limit,
        )
        claude_max_tokens = st.number_input(
            "Giới hạn đầu ra Claude (tokens)",
            min_value=1,
            max_value=max_token_limit,
            value=default_max_tokens,
            step=1024,
            help="Đây là trần đầu ra cho một câu trả lời. Backend sẽ kiểm tra giới hạn của model đang chọn.",
            key=f"claude_max_tokens_{model_id or 'default'}",
        )

    rag_mode_options = [
        ("Theo cấu hình server", None),
        ("Dùng RAG", True),
        ("Không dùng RAG", False),
    ]
    rag_mode_label = st.selectbox(
        "Ngữ cảnh tài liệu",
        [label for label, _ in rag_mode_options],
        help="Theo cấu hình server sẽ dùng biến USE_RAG trong .env. Hai lựa chọn còn lại sẽ ghi đè cho riêng câu hỏi này.",
    )
    rag_mode = dict(rag_mode_options)[rag_mode_label]

    question = st.text_area(
        "Câu hỏi",
        placeholder="Vì sao con người sợ thất bại? (Lưu ý hạn chế dùng các AI review lẫn nhau nếu chế độ thu thập dữ liệu để train model AI được bật, vì sẽ vướng vào điểm mơ hồ không được dùng Output để train model cạnh tranh vv...)",
        height=120,
    )

    # Select multiple perspectives (default all)
    selected_perspectives = st.multiselect(
        "Chọn góc nhìn (có thể chọn nhiều)",
        options=list(PERSPECTIVES.keys()),
        default=list(PERSPECTIVES.keys()),
        format_func=lambda key: PERSPECTIVES[key]["vi"] if "vi" in PERSPECTIVES[key] else key,
    )
    conciseness_label = st.selectbox(
        "Độ dài câu trả lời / Answer length",
        options=list(CONCISENESS_OPTIONS.keys()),
        index=1,
        help="Mỗi mục (tóm tắt, góc nhìn, tương đồng/khác biệt) dùng dải câu linh hoạt; nguồn tham khảo không bị giới hạn.",
    )
    conciseness = CONCISENESS_OPTIONS[conciseness_label]

    if st.button("Hỏi WisdomLens", type="primary"):
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            payload = {
                "question": question.strip(),
                "language": language,
                "provider": selected_provider,
                "conciseness": conciseness,
            }
            if selected_perspectives:
                payload["perspectives"] = selected_perspectives
            if rag_mode is not None:
                payload["use_rag"] = rag_mode
            if model_id:
                payload["model"] = model_id
            if claude_max_tokens is not None:
                payload["claude_max_tokens"] = claude_max_tokens
            response = None
            try:
                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json=payload,
                    timeout=BACKEND_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                st.session_state["latest_ask_result"] = response.json()
            except requests.exceptions.ConnectionError:
                st.error(f"Could not reach the backend. Make sure FastAPI is running at {BACKEND_URL}.")
            except requests.exceptions.Timeout:
                st.error("The backend took too long to respond. Please try again.")
            except requests.exceptions.HTTPError:
                show_backend_error(response, "Could not get an answer.")
            except ValueError:
                st.error("Backend returned invalid JSON.")

    if st.session_state.get("latest_ask_result"):
        st.divider()
        render_answer(st.session_state["latest_ask_result"], key_prefix="ask_latest")

with tab_history:
    if "history_query" not in st.session_state:
        st.session_state.history_query = ""

    search_text = st.text_input(
        "Tìm câu hỏi đã lưu",
        value=st.session_state.history_query,
    )
    if st.button("Tìm lịch sử"):
        st.session_state.history_query = search_text.strip()

    params = {"limit": 20}
    if st.session_state.history_query:
        params["q"] = st.session_state.history_query

    response = None
    try:
        response = requests.get(f"{BACKEND_URL}/inquiries", params=params, timeout=10)
        response.raise_for_status()
        inquiries = response.json()

        if not inquiries:
            st.info("No results.")
        else:
            labels = {format_inquiry_label(item): item["id"] for item in inquiries}
            selected_label = st.selectbox("Chọn câu hỏi đã lưu", list(labels.keys()))
            inquiry_id = labels[selected_label]

            detail_response = None
            try:
                detail_response = requests.get(f"{BACKEND_URL}/inquiries/{inquiry_id}", timeout=10)
                detail_response.raise_for_status()
            except requests.exceptions.HTTPError:
                show_backend_error(detail_response, "Could not load detail.")
                st.stop()

            detail = detail_response.json()
            st.markdown(f"**Question:** {detail.get('question', '')}")
            meta_parts = [f"Source: {detail.get('source', '')}"]
            if detail.get("ai_source"):
                meta_parts.append(f"AI source: {detail['ai_source']}")
            if detail.get("answer_type") in {"manual_research", "manual_answer"}:
                meta_parts.append("Manual research")
            topics = detail.get("topics") or []
            if topics:
                topic_names = [TOPIC_LABELS.get(topic, topic) for topic in topics]
                meta_parts.append("Chủ đề: " + ", ".join(topic_names))
            lang_code = detail.get("language", "")
            if lang_code:
                lang_display = "Tiếng Việt" if lang_code == "vi" else "English"
                meta_parts.append(f"Language: {lang_display}")
            if detail.get("model"):
                meta_parts.append(f"Model: {detail['model']}")
            if detail.get("parent_id"):
                meta_parts.append(f"🌿 Phiên bản sửa từ #{detail['parent_id']}")
            if detail.get("created_at"):
                meta_parts.append(f"Time: {detail['created_at']}")
            st.caption(" | ".join(meta_parts))

            render_answer(detail, key_prefix=f"hist_{inquiry_id}")

    except requests.exceptions.ConnectionError:
        st.error(f"Could not reach the backend. Make sure FastAPI is running at {BACKEND_URL}.")
    except requests.exceptions.Timeout:
        st.error("The backend took too long to respond. Please try again.")
    except requests.exceptions.HTTPError:
        show_backend_error(response, "Could not load history.")

with tab_manual_research:
    render_manual_research_tab()

with tab_prompts:
    render_prompt_management_tab()

with tab_retrieve:
    st.header("Semantic Retrieval")
    retrieve_query = st.text_input(
        "Nhập truy vấn để tìm chunk",
        value="Why do humans suffer?",
        help="Search the document chunks stored in the RAG database.",
    )
    retrieve_limit = st.slider(
        "Số kết quả",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
    )

    refresh_col1, refresh_col2 = st.columns([1, 2])
    with refresh_col1:
        refresh_document_id = st.number_input(
            "Document ID để refresh (không bắt buộc)",
            min_value=0,
            value=0,
            step=1,
            help="Refresh only chunks for a specific document, or leave blank to refresh all missing embeddings.",
        )
    with refresh_col2:
        refresh_limit = st.number_input(
            "Số chunk tối đa cần refresh",
            min_value=0,
            value=50,
            step=1,
            help="Limit the number of missing chunk embeddings refreshed in one request.",
        )

    if st.button("Refresh missing chunk embeddings", key="refresh_embeddings"):
        try:
            refresh_response = refresh_missing_embeddings(
                document_id=refresh_document_id if refresh_document_id > 0 else None,
                limit=refresh_limit if refresh_limit > 0 else None,
            )
            st.success(
                f"Refreshed {refresh_response.get('refreshed_count', 0)} chunks, "
                f"failed {refresh_response.get('failed_count', 0)}."
            )
            if refresh_response.get("quota_exhausted"):
                st.warning("Embedding quota exhausted. Please check Gemini billing/quotas and retry later.")
            if refresh_response.get("errors"):
                st.error("Some chunks failed to refresh. Check backend logs.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not refresh embeddings: {exc}")
        except ValueError:
            st.error("Backend returned invalid JSON during embedding refresh.")

    if st.button("Search chunks", key="retrieve_search"):
        if not retrieve_query.strip():
            st.warning("Please enter a query text for retrieval.")
        else:
            try:
                results = load_retrieve_results(retrieve_query.strip(), retrieve_limit)
                if not results:
                    st.info("No matching chunks found.")
                else:
                    st.success(f"Found {len(results)} matching chunks.")
                    for chunk in results:
                        score = chunk.get("score")
                        metadata = chunk.get("metadata", {})
                        embedding_model = chunk.get("embedding_model")
                        label = f"Chunk #{chunk.get('id')} - Document #{chunk.get('document_id')}"
                        with st.expander(
                            f"{label} - score: {score:.4f}"
                            if isinstance(score, (int, float))
                            else label
                        ):
                            st.write(chunk.get("content", ""))
                            if embedding_model:
                                st.caption(f"Embedding model: {embedding_model}")
                            st.markdown("**Metadata**")
                            st.json(metadata)
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not retrieve chunks: {exc}")
            except ValueError:
                st.error("Backend returned invalid JSON during retrieval.")

with tab_documents:
    st.header("Tài liệu RAG")

    with st.expander("Thêm tài liệu", expanded=True):
        title = st.text_input("Tiêu đề", value="")
        category = st.text_input("Danh mục", value="Buddhism")
        author = st.text_input("Tác giả", value="")
        source_url = st.text_input("Source URL", value="")
        content = st.text_area(
            "Nội dung",
            value="This is test content. It will be split into chunks.",
            height=180,
        )

        if st.button("Tạo tài liệu"):
            if not title.strip() or not category.strip() or not content.strip():
                st.warning("Please enter title, category, and content.")
            else:
                payload = {
                    "title": title.strip(),
                    "category": category.strip(),
                    "author": author.strip() or None,
                    "source_url": source_url.strip() or None,
                    "content": content.strip(),
                }
                response = None
                try:
                    response = requests.post(f"{BACKEND_URL}/rag/documents", json=payload, timeout=30)
                    response.raise_for_status()
                    document = response.json()
                    st.success(f"Created document #{document.get('id')}.")
                    st.json(document)
                except requests.exceptions.ConnectionError:
                    st.error(f"Could not reach the backend. Make sure FastAPI is running at {BACKEND_URL}.")
                except requests.exceptions.Timeout:
                    st.error("The backend took too long to respond. Please try again.")
                except requests.exceptions.HTTPError:
                    show_backend_error(response, "Could not create document.")
                except ValueError:
                    st.error("Backend returned invalid JSON.")

    with st.expander("Upload PDF/TXT", expanded=False):
        upload_title = st.text_input("Title (file)", value="", key="upload_title")
        upload_category = st.text_input("Category (file)", value="Buddhism", key="upload_category")
        upload_author = st.text_input("Author (file)", value="", key="upload_author")
        upload_source_url = st.text_input("Source URL (file)", value="", key="upload_source_url")
        upload_file = st.file_uploader("Choose a PDF or TXT file", type=["pdf", "txt"], key="upload_file")

        if st.button("Upload and create document", key="upload_button"):
            if not upload_title.strip() or not upload_category.strip() or upload_file is None:
                st.warning("Please enter title, category, and choose a file.")
            else:
                try:
                    files = {
                        "file": (upload_file.name, upload_file.getvalue(), upload_file.type or "application/octet-stream"),
                    }
                    data = {
                        "title": upload_title.strip(),
                        "category": upload_category.strip(),
                        "author": upload_author.strip() or "",
                        "source_url": upload_source_url.strip() or "",
                    }
                    response = requests.post(
                        f"{BACKEND_URL}/rag/documents/upload",
                        data=data,
                        files=files,
                        timeout=60,
                    )
                    response.raise_for_status()
                    document = response.json()
                    st.success(f"Uploaded and created document #{document.get('id')}.")
                    st.json(document)
                except requests.exceptions.ConnectionError:
                    st.error(f"Could not reach the backend. Make sure FastAPI is running at {BACKEND_URL}.")
                except requests.exceptions.Timeout:
                    st.error("The backend took too long to respond. Please try again.")
                except requests.exceptions.HTTPError:
                    show_backend_error(response, "Could not upload the file.")
                except ValueError:
                    st.error("Backend returned invalid JSON.")

    st.write("---")
    st.subheader("Danh sách tài liệu")

    try:
        documents = load_documents()
        if not documents:
            st.info("No documents yet.")
        else:
            labels = {format_document_label(item): item["id"] for item in documents}
            selected_label = st.selectbox("Chọn tài liệu", list(labels.keys()))
            document_id = labels[selected_label]

            try:
                chunks = load_document_chunks(document_id)
                st.markdown(f"**Document:** {selected_label}")
                st.write(f"Chunk count: {len(chunks)}")
                for chunk in chunks:
                    with st.expander(
                        f"Chunk #{chunk.get('id')} - Index {chunk.get('metadata', {}).get('chunk_index', '?')}"
                    ):
                        st.write(chunk.get("content", ""))
                        embedding_model = chunk.get("embedding_model")
                        if embedding_model:
                            st.caption(f"Embedding model: {embedding_model}")
                        st.markdown("**Metadata**")
                        st.json(chunk.get("metadata", {}))
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not load document chunks: {exc}")
    except requests.exceptions.RequestException:
        st.error(f"Could not reach the backend to load documents at {BACKEND_URL}.")
