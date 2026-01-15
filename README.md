# Reflexion Agent (LangChain + LangGraph)

This project replicates the Medium tutorial “Building a Self-Correcting AI: A Deep Dive into the Reflexion Agent with LangChain and LangGraph.” It implements a multi-stage research agent that drafts, critiques, searches, and revises answers.

## Setup
1. Python 3.10+ recommended.
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy the env template and add your keys (template is prefilled with sample values):
   ```bash
   cp env.example .env
   ```
   - `GOOGLE_API_KEY`=your_key_here
   - `MODEL_PROVIDER`=google_genai
   - `MODEL_ID`=gemini-2.0-flash-exp
   - `TAVILY_API_KEY`=

## Run
```bash
python graph.py
```
The demo run uses the sample prompt from the tutorial and streams each LangGraph step to the console.

## Files
- `models.py` — Pydantic models: `Reflection`, `AnswerQuestion`, `ReviseAnswer`.
- `chains.py` — Responder and reviser chains using Google Gemini via `ChatGoogleGenerativeAI` with tool binding.
- `tools.py` — Tavily search tool wrapper.
- `graph.py` — LangGraph orchestration with responder → search → reviser loop.
- `requirements.txt` — Dependencies matching the tutorial stack.
- `env.example` — Environment template with empty keys.
