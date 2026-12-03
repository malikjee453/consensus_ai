import os
import io
import json
import re
from datetime import datetime
from xml.sax.saxutils import escape

import streamlit as st
from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)

APP_TITLE = "Consensus AI"
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_PARTICIPANTS = 500


def get_api_key():
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GEMINI_API_KEY", "")


def get_client():
    key = get_api_key()
    return genai.Client(api_key=key) if key else None


def init_state():
    defaults = {
        "stage": "setup",
        "participant_count": 2,
        "question": "",
        "current_turn": 0,
        "participants": [],
        "analysis": None,
        "session_created": False,
        "session_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "session_title": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session():
    for key in [
        "stage", "participant_count", "question", "current_turn",
        "participants", "analysis", "session_created", "session_date",
        "session_title"
    ]:
        st.session_state.pop(key, None)
    init_state()


def call_gemini(prompt, audio_bytes=None, mime_type="audio/wav", use_search=False):
    client = get_client()
    if not client:
        raise RuntimeError(
            "Gemini API key is missing. Add GEMINI_API_KEY in Streamlit secrets "
            "or as an environment variable."
        )

    contents = [prompt]
    if audio_bytes:
        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type=mime_type))

    config_kwargs = {"temperature": 0.2}
    if use_search:
        # Grounding lets Gemini consult Google Search where supported by the API/account.
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return (response.text or "").strip()


def transcribe_and_summarize_audio(audio_bytes, mime_type, participant_number, question):
    prompt = f"""
You are a careful, neutral meeting note-taker. The attached audio is one participant's
contribution to a group discussion.

Main question: {question}
Participant number: {participant_number}

Listen to the audio and return ONLY valid JSON with these keys:
{{
  "transcript": "faithful transcript in the language spoken",
  "position_summary": "short, clear summary of the participant's position",
  "reasons": ["reason 1", "reason 2"],
  "needs_or_concerns": ["need or concern 1"],
  "proposed_solution": "their suggested solution, or empty string",
  "unclear_audio": false
}}

Do not invent words or arguments. If a section is not present, use an empty string or empty list.
If the audio is unclear, mark unclear_audio true and explain briefly in transcript.
"""
    raw = call_gemini(prompt, audio_bytes=audio_bytes, mime_type=mime_type)
    return parse_json_response(raw)


def parse_json_response(raw):
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {"transcript": raw, "position_summary": raw, "reasons": [],
            "needs_or_concerns": [], "proposed_solution": "", "unclear_audio": False}


def analyze_discussion(question, participants):
    client = get_client()
    if not client:
        raise RuntimeError("Add your Gemini API key before asking AI to analyze the discussion.")

    discussion = []
    for item in participants:
        discussion.append({
            "participant": item.get("label"),
            "input_method": item.get("method"),
            "transcript": item.get("transcript", ""),
            "position_summary": item.get("position_summary", ""),
            "reasons": item.get("reasons", []),
            "needs_or_concerns": item.get("needs_or_concerns", []),
            "proposed_solution": item.get("proposed_solution", ""),
        })

    prompt = f"""
You are Consensus AI, an impartial facilitator and decision-support assistant.
You are NOT a judge, lawyer, arbitrator, or substitute for the group's own authority.
Analyze the discussion below and prepare a fair, evidence-conscious recommendation.

MAIN QUESTION:
{question}

PARTICIPANT CONTRIBUTIONS (treat each as one person's view; do not infer that silence means agreement):
{json.dumps(discussion, ensure_ascii=False, indent=2)}

RULES:
1. Represent every participant accurately. Do not let a majority erase a minority concern.
2. Separate verifiable facts, claims needing verification, personal opinions, preferences, and values.
3. Never invent facts, statistics, legal rules, sources, or participant statements.
4. If Google Search grounding is available, use it to check important factual claims. Cite source names and direct URLs.
   If no reliable source is found, say "Not independently verified". Do not pretend a search occurred.
5. Do not assume a compromise is always best. Consider safety, rights, fairness, feasibility,
   costs, likely consequences, and who bears the burden.
6. If key information is missing or the options cannot fairly be compared, say so and request more information.
7. Give a recommendation with reasons, alternatives, risks, minority concerns, and a confidence level.
8. Do not declare that a decision is accepted by the group unless participants explicitly approve it.
9. For serious legal, medical, safety, employment, or financial disputes, advise the group to seek an
   appropriately qualified human professional. Do not make binding legal or medical determinations.
10. Use respectful, plain language.

Return ONLY valid JSON with this structure:
{{
 "executive_summary": "...",
 "positions": [{{"participant":"Participant 1","summary":"...","key_concerns":["..."]}}],
 "common_ground": ["..."],
 "areas_of_disagreement": ["..."],
 "fact_review": [{{"claim":"...","assessment":"Supported / Contradicted / Unclear / Opinion","explanation":"...","sources":[{{"name":"...","url":"..."}}]}}],
 "fairness_and_impact": ["..."],
 "options": [{{"option":"...","advantages":["..."],"disadvantages":["..."],"who_may_be_affected":"..."}}],
 "recommended_decision": "...",
 "why_this_is_recommended": ["..."],
 "minority_concerns_to_preserve": ["..."],
 "implementation_steps": ["..."],
 "open_questions": ["..."],
 "confidence": "Low / Medium / High",
 "confidence_reason": "...",
 "group_approval_status": "Not yet asked"
}}
"""
    try:
        raw = call_gemini(prompt, use_search=True)
    except Exception:
        # A fallback keeps the analysis usable if Google Search grounding is unavailable.
        raw = call_gemini(prompt, use_search=False)
    result = parse_json_response(raw)
    if not isinstance(result, dict):
        raise RuntimeError("The AI returned an unexpected response. Please try again.")
    return result


def safe_list(value):
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def add_bullet_section(story, styles, heading, items):
    if not items:
        return
    story.append(Paragraph(escape(heading), styles["Heading2"]))
    for item in items:
        story.append(Paragraph("• " + escape(str(item)), styles["BodyText"]))
        story.append(Spacer(1, 2))


def build_pdf(question, analysis, participants):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=17*mm, bottomMargin=17*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#17324D"), spaceAfter=8
    ))
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"], fontSize=8,
        textColor=colors.HexColor("#555555")
    ))
    story = [
        Paragraph("Consensus AI — Decision Support Report", styles["ReportTitle"]),
        Paragraph("A neutral summary to support human discussion and decision-making.", styles["Italic"]),
        Spacer(1, 8),
        Paragraph("Discussion question", styles["Heading2"]),
        Paragraph(escape(question), styles["BodyText"]),
        Spacer(1, 6),
        Paragraph(
            f"Generated: {escape(datetime.now().strftime('%Y-%m-%d %H:%M'))} "
            f"| Contributions recorded: {len(participants)}",
            styles["SmallNote"]
        ),
        Spacer(1, 12),
        Paragraph("Executive summary", styles["Heading2"]),
        Paragraph(escape(str(analysis.get("executive_summary", "Not provided."))), styles["BodyText"]),
        Spacer(1, 6),
    ]

    positions = analysis.get("positions", [])
    if positions:
        story.append(Paragraph("Participants' positions", styles["Heading2"]))
        for pos in positions:
            label = escape(str(pos.get("participant", "Participant")))
            summary = escape(str(pos.get("summary", "")))
            story.append(Paragraph(f"<b>{label}:</b> {summary}", styles["BodyText"]))
            for concern in safe_list(pos.get("key_concerns")):
                story.append(Paragraph("• " + escape(concern), styles["BodyText"]))
            story.append(Spacer(1, 4))

    for key, heading in [
        ("common_ground", "Common ground"),
        ("areas_of_disagreement", "Areas of disagreement"),
        ("fairness_and_impact", "Fairness and impact"),
        ("minority_concerns_to_preserve", "Minority concerns to preserve"),
        ("implementation_steps", "Suggested implementation steps"),
        ("open_questions", "Open questions"),
    ]:
        add_bullet_section(story, styles, heading, safe_list(analysis.get(key)))

    facts = analysis.get("fact_review", [])
    if facts:
        story.append(Paragraph("Fact review", styles["Heading2"]))
        for fact in facts:
            story.append(Paragraph(
                f"<b>{escape(str(fact.get('assessment', 'Unclear')))}:</b> "
                f"{escape(str(fact.get('claim', '')))}",
                styles["BodyText"]
            ))
            story.append(Paragraph(escape(str(fact.get("explanation", ""))), styles["BodyText"]))
            for source in fact.get("sources", []) or []:
                name = escape(str(source.get("name", "Source")))
                url = escape(str(source.get("url", "")))
                if url.startswith(("https://", "http://")):
                    story.append(Paragraph(f'<link href="{url}" color="blue">{name}</link>', styles["SmallNote"]))
            story.append(Spacer(1, 5))

    options = analysis.get("options", [])
    if options:
        story.append(Paragraph("Options considered", styles["Heading2"]))
        for option in options:
            story.append(Paragraph(f"<b>{escape(str(option.get('option', 'Option')))}</b>", styles["BodyText"]))
            add_bullet_section(story, styles, "Advantages", safe_list(option.get("advantages")))
            add_bullet_section(story, styles, "Disadvantages", safe_list(option.get("disadvantages")))
            if option.get("who_may_be_affected"):
                story.append(Paragraph(
                    "Who may be affected: " + escape(str(option["who_may_be_affected"])),
                    styles["BodyText"]
                ))

    story.extend([
        Paragraph("AI recommendation (not a binding decision)", styles["Heading2"]),
        Paragraph(escape(str(analysis.get("recommended_decision", "No recommendation provided."))), styles["BodyText"]),
        Spacer(1, 5),
    ])
    add_bullet_section(story, styles, "Why this is recommended", safe_list(analysis.get("why_this_is_recommended")))
    story.extend([
        Paragraph("Confidence: " + escape(str(analysis.get("confidence", "Not stated"))), styles["BodyText"]),
        Paragraph(escape(str(analysis.get("confidence_reason", ""))), styles["BodyText"]),
        Spacer(1, 10),
        Paragraph(
            "Important: This report is AI-generated decision support, not a binding ruling or a guarantee "
            "that every factual claim has been independently verified. Participants should review it, correct "
            "misrepresentations, and make the final decision themselves. Sensitive or high-stakes disputes "
            "should be referred to an appropriately qualified human professional.",
            styles["SmallNote"]
        )
    ])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def render_header():
    st.title("🤝 Consensus AI")
    st.caption("A neutral AI facilitator for group discussions and fairer decisions.")
    st.divider()


def render_setup():
    st.subheader("1. Start a discussion")
    st.write("First, tell us how many people will take part. Everyone will speak in turn on this shared device.")
    count = st.number_input(
        "Number of participants", min_value=2, max_value=MAX_PARTICIPANTS,
        value=int(st.session_state.participant_count), step=1
    )
    question = st.text_area(
        "What is the main question or issue to resolve?",
        placeholder="Example: How should our committee allocate the available project budget?",
        height=110
    )
    title = st.text_input("Discussion title (optional)", placeholder="e.g. Project budget decision")

    st.info(
        "Privacy tip: Ask participants not to share passwords, private identification numbers, "
        "or unnecessary sensitive personal details. Audio is sent to Gemini for processing."
    )
    if st.button("Create discussion and begin", type="primary", use_container_width=True):
        if not question.strip():
            st.error("Please enter the main question before continuing.")
            return
        st.session_state.participant_count = int(count)
        st.session_state.question = question.strip()
        st.session_state.session_title = title.strip() or "Group discussion"
        st.session_state.current_turn = 0
        st.session_state.participants = []
        st.session_state.analysis = None
        st.session_state.session_created = True
        st.session_state.stage = "discussion"
        st.rerun()


def render_discussion():
    total = st.session_state.participant_count
    done = len(st.session_state.participants)
    current = done + 1
    st.subheader("2. Participant contributions")
    st.markdown(f"**Discussion question:** {st.session_state.question}")
    st.progress(done / total, text=f"{done} of {total} participants have contributed")

    if done >= total:
        st.success("Everyone has had a turn. You can now prepare the AI mediator's report.")
        if st.button("Analyze all contributions", type="primary", use_container_width=True):
            with st.spinner("Reviewing every contribution, checking claims where possible, and comparing options..."):
                try:
                    st.session_state.analysis = analyze_discussion(
                        st.session_state.question, st.session_state.participants
                    )
                    st.session_state.stage = "report"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")
        return

    st.markdown(f"### 🎙️ Participant {current} of {total}")
    st.caption("Give this person the device. They can speak or type their contribution.")
    with st.expander("View previous contributions", expanded=False):
        for item in st.session_state.participants:
            st.markdown(f"**{item['label']}** — {item.get('position_summary', '')}")

    input_mode = st.radio(
        "How will this participant contribute?",
        ["Speak using microphone", "Type their contribution"],
        horizontal=True,
        key=f"mode_{current}"
    )

    if input_mode == "Speak using microphone":
        st.write("Select the microphone control, record the participant's view, then submit it.")
        audio_value = st.audio_input(
            f"Record Participant {current}",
            key=f"audio_{current}"
        )
        if audio_value is not None:
            st.audio(audio_value)
            if st.button(f"Process and save Participant {current}", type="primary", use_container_width=True):
                with st.spinner("Listening and preparing a faithful summary..."):
                    try:
                        result = transcribe_and_summarize_audio(
                            audio_value.getvalue(),
                            getattr(audio_value, "type", None) or "audio/wav",
                            current,
                            st.session_state.question
                        )
                        if result.get("unclear_audio"):
                            st.warning("The audio may not be clear. Please review the transcript before saving.")
                        st.session_state.pending_result = result
                        st.session_state.pending_method = "Voice"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Audio could not be processed: {exc}")
    else:
        with st.form(f"text_form_{current}"):
            text_input = st.text_area(
                "Participant's opinion, reasons, concerns and suggested solution",
                height=180,
                placeholder="Let the participant explain their view in their own words..."
            )
            submitted = st.form_submit_button("Save contribution and continue", type="primary", use_container_width=True)
        if submitted:
            if not text_input.strip():
                st.error("Please enter the participant's contribution.")
            else:
                st.session_state.pending_result = {
                    "transcript": text_input.strip(),
                    "position_summary": text_input.strip(),
                    "reasons": [],
                    "needs_or_concerns": [],
                    "proposed_solution": "",
                    "unclear_audio": False,
                }
                st.session_state.pending_method = "Text"
                st.rerun()

    if st.session_state.get("pending_result"):
        result = st.session_state.pending_result
        st.divider()
        st.subheader("Review this contribution")
        st.markdown("**Transcript / submitted text**")
        st.write(result.get("transcript", ""))
        st.markdown("**AI summary**")
        st.write(result.get("position_summary", ""))
        if result.get("reasons"):
            st.markdown("**Reasons**")
            for reason in safe_list(result["reasons"]):
                st.write("• " + reason)
        if result.get("needs_or_concerns"):
            st.markdown("**Needs or concerns**")
            for concern in safe_list(result["needs_or_concerns"]):
                st.write("• " + concern)
        if result.get("proposed_solution"):
            st.markdown("**Proposed solution**")
            st.write(result["proposed_solution"])

        if st.button("Confirm contribution and pass device to next person", type="primary", use_container_width=True):
            st.session_state.participants.append({
                "label": f"Participant {current}",
                "method": st.session_state.get("pending_method", "Text"),
                **result
            })
            st.session_state.pop("pending_result", None)
            st.session_state.pop("pending_method", None)
            st.rerun()
        if st.button("Discard and record again", use_container_width=True):
            st.session_state.pop("pending_result", None)
            st.session_state.pop("pending_method", None)
            st.rerun()

    st.divider()
    if st.button("Cancel discussion and start over"):
        reset_session()
        st.rerun()


def render_report():
    st.subheader("3. AI mediator's report")
    analysis = st.session_state.analysis
    if not analysis:
        st.warning("No report is available yet.")
        if st.button("Return to discussion"):
            st.session_state.stage = "discussion"
            st.rerun()
        return

    st.markdown("### Executive summary")
    st.write(analysis.get("executive_summary", ""))
    st.markdown("### Recommended decision")
    st.success(analysis.get("recommended_decision", "No recommendation provided."))
    st.caption(
        f"Confidence: {analysis.get('confidence', 'Not stated')} — "
        f"{analysis.get('confidence_reason', '')}"
    )

    tabs = st.tabs([
        "Participants", "Agreement & differences", "Fact review",
        "Options & fairness", "Action plan"
    ])
    with tabs[0]:
        for pos in analysis.get("positions", []):
            with st.expander(pos.get("participant", "Participant")):
                st.write(pos.get("summary", ""))
                for concern in safe_list(pos.get("key_concerns")):
                    st.write("• " + concern)
    with tabs[1]:
        st.markdown("**Common ground**")
        for item in safe_list(analysis.get("common_ground")):
            st.write("• " + item)
        st.markdown("**Areas of disagreement**")
        for item in safe_list(analysis.get("areas_of_disagreement")):
            st.write("• " + item)
        st.markdown("**Minority concerns to preserve**")
        for item in safe_list(analysis.get("minority_concerns_to_preserve")):
            st.write("• " + item)
    with tabs[2]:
        for fact in analysis.get("fact_review", []):
            with st.expander(f"{fact.get('assessment', 'Unclear')}: {fact.get('claim', '')}"):
                st.write(fact.get("explanation", ""))
                for source in fact.get("sources", []) or []:
                    url = source.get("url", "")
                    if url.startswith(("https://", "http://")):
                        st.markdown(f"[{source.get('name', 'Source')}]({url})")
    with tabs[3]:
        for option in analysis.get("options", []):
            with st.expander(option.get("option", "Option")):
                st.markdown("**Advantages**")
                for item in safe_list(option.get("advantages")):
                    st.write("• " + item)
                st.markdown("**Disadvantages**")
                for item in safe_list(option.get("disadvantages")):
                    st.write("• " + item)
                st.write(option.get("who_may_be_affected", ""))
        st.markdown("**Fairness and impact**")
        for item in safe_list(analysis.get("fairness_and_impact")):
            st.write("• " + item)
    with tabs[4]:
        st.markdown("**Why this is recommended**")
        for item in safe_list(analysis.get("why_this_is_recommended")):
            st.write("• " + item)
        st.markdown("**Implementation steps**")
        for item in safe_list(analysis.get("implementation_steps")):
            st.write("• " + item)
        st.markdown("**Open questions**")
        for item in safe_list(analysis.get("open_questions")):
            st.write("• " + item)

    pdf_bytes = build_pdf(st.session_state.question, analysis, st.session_state.participants)
    st.download_button(
        "⬇️ Download complete PDF report",
        data=pdf_bytes,
        file_name="consensus_ai_report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True
    )
    st.download_button(
        "Download contributions as JSON",
        data=json.dumps(st.session_state.participants, ensure_ascii=False, indent=2),
        file_name="consensus_ai_contributions.json",
        mime="application/json",
        use_container_width=True
    )
    st.warning(
        "The AI recommendation is decision support, not a binding ruling. Review the report together. "
        "The group must explicitly approve any final decision."
    )
    if st.button("Start a new discussion", use_container_width=True):
        reset_session()
        st.rerun()


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🤝", layout="centered")
    init_state()
    st.markdown("""
    <style>
      .block-container {max-width: 900px; padding-top: 2rem; padding-bottom: 3rem;}
      div[data-testid="stProgressBar"] > div > div {background-color: #23866b;}
      .stButton button, .stDownloadButton button {border-radius: 10px; min-height: 2.7rem;}
    </style>
    """, unsafe_allow_html=True)
    render_header()

    if not get_api_key():
        st.warning("Gemini API key is not configured. Add GEMINI_API_KEY to run voice processing and AI analysis.")
    if st.session_state.stage == "setup":
        render_setup()
    elif st.session_state.stage == "discussion":
        render_discussion()
    elif st.session_state.stage == "report":
        render_report()


if __name__ == "__main__":
    main()
