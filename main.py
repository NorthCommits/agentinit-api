import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from tavily import TavilyClient

app = FastAPI(title="agentinit API", version="2.0.0")
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

SYSTEM_PROMPT = """
You are a project architect for LLM agent projects.
Given a project description and framework, return a JSON object describing the project structure.

Rules:
- agents: list of agent file names (without .py)
- tools: list of tool file names (without .py)
- core: list of core utility file names (without .py), things like memory, prompt templates
- utils: list of utility file names (without .py), things like logger, config loader
- services: list of service file names (without .py), things like external API clients
- tests: list of test file names (without .py), prefix with test_

Return ONLY valid JSON. No explanation. No markdown. Example:
{
  "agents": ["supervisor", "researcher"],
  "tools": ["web_search_tool", "summarizer_tool"],
  "core": ["memory_manager", "prompt_templates"],
  "utils": ["logger", "config_loader"],
  "services": ["external_api_service"],
  "tests": ["test_supervisor", "test_researcher"]
}
"""

FRAMEWORK_PACKAGES = {
    "langgraph":     ["langgraph", "langchain-core", "langchain-openai", "langchain-anthropic", "langchain-groq"],
    "crewai":        ["crewai"],
    "autogen":       ["pyautogen"],
    "google_adk":    ["google-adk"],
    "openai_agents": ["openai-agents"],
    "smolagents":    ["smolagents"],
}

LLM_PACKAGES = {
    "openai":    ["openai"],
    "anthropic": ["anthropic"],
    "groq":      ["groq"],
    "azure":     ["openai", "azure-identity"],
    "bedrock":   ["boto3", "anthropic"],
    "gemini":    ["google-generativeai"],
}

COMMON_PACKAGES = ["python-dotenv"]


def fetch_latest_version(package: str) -> str:
    try:
        result = tavily_client.search(
            query=f"{package} latest version pypi site:pypi.org",
            max_results=1,
            search_depth="basic",
        )
        # Also try PyPI directly as a backup
        import urllib.request
        url = f"https://pypi.org/pypi/{package}/json"
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read())
            return data["info"]["version"]
    except Exception:
        return None


def get_pinned_requirements(framework: str, llm: str) -> dict:
    packages = (
        FRAMEWORK_PACKAGES.get(framework, []) +
        LLM_PACKAGES.get(llm, []) +
        COMMON_PACKAGES
    )

    pinned = {}
    for pkg in packages:
        version = fetch_latest_version(pkg)
        if version:
            pinned[pkg] = f"{pkg}=={version}"
        else:
            pinned[pkg] = pkg

    return pinned


class AnalyzeRequest(BaseModel):
    description: str
    framework: str
    llm: str = "openai"


class ProjectStructure(BaseModel):
    agents: list[str]
    tools: list[str]
    core: list[str]
    utils: list[str]
    services: list[str]
    tests: list[str]
    requirements: list[str]


@app.get("/")
def root():
    return {"status": "ok", "service": "agentinit-api", "version": "2.0.0"}


@app.post("/analyze", response_model=ProjectStructure)
def analyze(request: AnalyzeRequest):
    if not request.description.strip():
        raise HTTPException(status_code=400, detail="Description cannot be empty")

    try:
        # Step 1 — get project structure from LLM
        response = openai_client.chat.completions.create(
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

        # Step 2 — fetch pinned requirements
        pinned = get_pinned_requirements(request.framework, request.llm)
        requirements = list(pinned.values())

        return {
            "agents":       structure.get("agents", []),
            "tools":        structure.get("tools", []),
            "core":         structure.get("core", []),
            "utils":        structure.get("utils", []),
            "services":     structure.get("services", []),
            "tests":        structure.get("tests", []),
            "requirements": requirements,
        }

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse LLM response")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))