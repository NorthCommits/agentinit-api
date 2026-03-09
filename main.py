import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="agentinit API", version="1.0.0")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are a project architect for LLM agent projects.
Given a project description and framework, return a JSON object describing the project structure.

Rules:
- agents: list of agent file names (without .py)
- tools: list of tool file names (without .py)
- core: list of core utility file names (without .py), things like memory, prompt templates
- utils: list of utility file names (without .py), things like logger, config loader
- tests: list of test file names (without .py), prefix with test_

Return ONLY valid JSON. No explanation. No markdown. Example:
{
  "agents": ["supervisor", "researcher", "analyst"],
  "tools": ["web_search_tool", "summarizer_tool"],
  "core": ["memory_manager", "prompt_templates"],
  "utils": ["logger", "config_loader"],
  "tests": ["test_supervisor", "test_researcher"]
}
"""


class AnalyzeRequest(BaseModel):
    description: str
    framework: str


class ProjectStructure(BaseModel):
    agents: list[str]
    tools: list[str]
    core: list[str]
    utils: list[str]
    tests: list[str]


@app.get("/")
def root():
    return {"status": "ok", "service": "agentinit-api"}


@app.post("/analyze", response_model=ProjectStructure)
def analyze(request: AnalyzeRequest):
    if not request.description.strip():
        raise HTTPException(status_code=400, detail="Description cannot be empty")

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Framework: {request.framework}\nDescription: {request.description}"}
            ],
            temperature=0.3,
            max_tokens=500,
        )

        raw = response.choices[0].message.content.strip()
        structure = json.loads(raw)
        return structure

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse LLM response as JSON")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))