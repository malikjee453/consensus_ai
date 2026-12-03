# Consensus AI — Streamlit MVP

Consensus AI is a shared-device, turn-based group discussion facilitator. An organizer enters the group size (2–500) and the main question. Each participant then speaks into the same device or types their contribution. Gemini helps transcribe voice contributions, summarize positions, compare concerns, review factual claims where Google Search grounding is available, and prepare a downloadable PDF report.

## Included
- Shared-device, one-person-at-a-time workflow
- 2 to 500 participants
- Voice recording and text fallback
- Review/edit checkpoint before a contribution is committed
- AI summary, common ground, disagreements, options, minority concerns and recommendation
- PDF report and JSON export

## Requirements
- Python 3.10+
- A Gemini API key from Google AI Studio
- Internet connection for Gemini processing

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Set the API key.

**Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
streamlit run app.py
```

**macOS/Linux**
```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
streamlit run app.py
```

Open the local URL shown by Streamlit, usually http://localhost:8501.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, `README.md`, and `.gitignore`.
2. In Streamlit Community Cloud, create an app and select your repository, branch, and `app.py`.
3. Open the app's **Settings → Secrets** and add:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

4. Save and redeploy.

Do not upload your API key to GitHub or put it directly in `app.py`.

## Shared-device workflow
1. Organizer selects the participant count and enters the main question.
2. Pass the device to Participant 1.
3. Participant records a voice contribution or types it.
4. Review the transcript and AI summary; confirm or discard.
5. Pass the device to the next participant.
6. After the final participant, generate and download the report.

## Important architecture and production limitations
This is a working MVP, not yet a production-grade case-management system.

- **Session storage:** contributions are held in Streamlit session state. They are not durable; refreshing, restarting, or losing the session may lose the discussion. For production, add a database such as PostgreSQL/Supabase and explicit save/resume.
- **Shared-device privacy:** participants can potentially see earlier contributions if the organizer opens the history panel. Use a private setting and clear screen between turns if appropriate. The app does not currently provide a private/anonymous ballot.
- **Voice and consent:** audio is sent to Google's Gemini API for processing. Obtain participants' informed consent before recording; disclose the provider and retention terms that apply to your API account. Do not record people secretly.
- **500-person sessions:** the app supports a configured maximum of 500 sequential contributions, but processing 500 long recordings in one request may exceed model context, cost, or time limits. For a large group, collect concise contributions and use a database plus staged/batched analysis with a final synthesis.
- **Fact checking:** the app attempts Google Search grounding when available and falls back to model-only analysis if grounding fails. Treat claims without reliable linked sources as unverified. Always independently check important claims.
- **Fairness:** AI recommendations are advisory. The system must not imply unanimous agreement or override legal rights, safety, or the group's own decision rules.
- **High-stakes issues:** disputes involving legal rights, employment, medical care, safeguarding, violence, or significant financial consequences need qualified human oversight.

## Suggested next production upgrades
1. Persistent database and session recovery.
2. Separate moderator/admin controls and participant privacy mode.
3. Manual correction of voice transcripts before saving.
4. Batch analysis for 100–500 participants.
5. Explicit participant approval / objection round after the recommendation.
6. Audit trail, export controls, deletion policy and access permissions.
7. Configurable decision rules (consensus, supermajority, ranked options, or advisory recommendation).

## Model
The starter project uses `gemini-2.5-flash`. If that model is unavailable to your API project, change `DEFAULT_MODEL` near the top of `app.py` to a currently available Gemini Flash model.
