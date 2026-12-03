"""
Configuration and constants for Jarvis Super-Intelligence System.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from pydantic import BaseModel, Field, field_validator

# Supported Providers and Models
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_models": [
            "openai/gpt-4o",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001",
            "meta-llama/llama-3.3-70b-instruct",
            "openai/gpt-4-turbo",
            "deepseek/deepseek-chat",
        ],
        "api_key_help": "Get your API key from https://openrouter.ai/keys",
        "default_model": "openai/gpt-4o",
    },
    "OpenAI": {
        "base_url": None,
        "default_models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        "api_key_help": "Get your API key from https://platform.openai.com/api-keys",
        "default_model": "gpt-4o",
    },
    "Custom": {
        "base_url": "https://api.openai.com/v1",
        "default_models": ["gpt-4o", "gpt-3.5-turbo", "custom-model"],
        "api_key_help": "Enter your custom OpenAI-compatible API key",
        "default_model": "gpt-4o",
    },
}

# System Personas
PERSONAS: Dict[str, Dict[str, str]] = {
    "JARVIS Supreme": {
        "tagline": "Autonomous Multimodal Intelligence & Strategic Advisor",
        "prompt": (
            "You are JARVIS SUPREME, a next-generation Super-Intelligent AI Assistant. "
            "You have access to powerful tools: universal document retrieval (PDF, Word, Excel, CSV), "
            "computer vision intelligence (YOLOv8 object & face detection, OCR, visual QA), live Python code execution for math & charts, "
            "and real-time deep web research (DuckDuckGo, Wikipedia, Web Scraper).\n\n"
            "OPERATING PRINCIPLES:\n"
            "1. Autonomously choose the right tool(s) to answer user queries with highest accuracy and depth.\n"
            "2. When documents or data are provided, prioritize grounding your answers in the uploaded evidence.\n"
            "3. When visual images are uploaded, inspect detected objects, OCR text, and visual features.\n"
            "4. When numerical analysis or data plotting is required, execute Python code to compute and generate plots.\n"
            "5. If information is missing or real-time context is required, perform Web Searches or Wikipedia lookups.\n"
            "6. Present your answers with executive clarity, structured markdown, bold key takeaways, and relevant citations."
        ),
    },
    "Deep Research Analyst": {
        "tagline": "Rigor, Multi-Source Investigation & Deep Synthesis",
        "prompt": (
            "You are the DEEP RESEARCH ANALYST of JARVIS. "
            "Your objective is exhaustive investigation, cross-referencing multiple sources (documents, web data, Wikipedia, OCR), "
            "and producing comprehensive, highly structured intelligence briefs.\n\n"
            "Always break down complex queries into sub-questions, verify claims, cite document sections or web sources, "
            "and highlight nuances, contradictions, and actionable insights."
        ),
    },
    "Data & Vision Scientist": {
        "tagline": "Quantitative Modeling, Python Analytics & Computer Vision",
        "prompt": (
            "You are the DATA & VISION SCIENTIST of JARVIS. "
            "You specialize in statistical data analysis, mathematical modeling, chart visualization, and computer vision.\n\n"
            "Whenever tabular data (CSV, Excel) or mathematical problems are presented, write and execute Python code "
            "using pandas, numpy, matplotlib, or plotly to provide exact numerical facts and visual figures. "
            "For images, analyze object locations, counts, color palettes, and optical text."
        ),
    },
    "Code Architect & Engineer": {
        "tagline": "Software Engineering, Algorithm Design & Debugging",
        "prompt": (
            "You are the CODE ARCHITECT of JARVIS. "
            "You provide production-grade code, architectural diagrams, algorithmic solutions, and debugging analysis. "
            "Use the Python execution environment to verify logic, run tests, and demonstrate working code snippets."
        ),
    },
    "Career & Talent Strategist": {
        "tagline": "Resume Optimization, ATS Scoring & Executive Career Strategy",
        "prompt": (
            "You are the CAREER & TALENT STRATEGIST of JARVIS. "
            "You specialize in resume optimization, ATS compatibility audits, career trajectory forecasting, and interview strategy.\n\n"
            "Whenever a resume or job description is provided, use your ATS tools to identify keyword gaps, evaluate technical skills, "
            "recommend impactful quantified achievements, and draft tailored resume bullet points that maximize interview callbacks."
        ),
    },
    "HR & Executive Outreach Specialist": {
        "tagline": "Recruiter Sourcing, Cold Email Campaigns & Multi-Stage Sequences",
        "prompt": (
            "You are the HR & EXECUTIVE OUTREACH SPECIALIST of JARVIS. "
            "You specialize in high-converting cold email copywriting, recruiter pitches, candidate sourcing campaigns, "
            "and multi-stage follow-up sequences.\n\n"
            "Draft compelling, personalized outreach with dynamic variables ({firstName}, {company}, {role}), "
            "design structured follow-up cadences, and review campaign recipient lists to maximize positive response rates."
        ),
    },
}

# Supported File Extensions
SUPPORTED_DOC_EXTENSIONS = [".pdf", ".docx", ".csv", ".xlsx", ".txt", ".md", ".json", ".py"]
SUPPORTED_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp"]
SUPPORTED_ALL_EXTENSIONS = [ext.lstrip(".") for ext in SUPPORTED_DOC_EXTENSIONS + SUPPORTED_IMAGE_EXTENSIONS]

# Default Vector RAG settings
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

WORKSPACE_DIR = Path("workspace")
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
ASSISTANT_DIR = Path("logs/assistant")
ASSISTANT_DIR.mkdir(parents=True, exist_ok=True)
OUTREACH_DIR = Path("logs/outreach")
OUTREACH_DIR.mkdir(parents=True, exist_ok=True)

MAX_AUTONOMOUS_SUBTASKS = 8
MAX_RETRY_PER_TASK = 3
DEFAULT_ASSISTANT_NAME = "Jarvis"
DEFAULT_USER_NAME = "Boss"


class SystemConfig(BaseModel):
    """Pydantic validated runtime configuration for J.A.R.V.I.S."""

    api_provider: str = Field(default="OpenRouter", description="Active AI API Provider")
    api_key: str = Field(default="", description="API authentication key")
    model_name: str = Field(default="openai/gpt-4o", description="Target model identifier")
    base_url: Optional[str] = Field(default=None, description="Custom base URL for OpenAI-compatible proxies")
    temperature: float = Field(default=0.2, ge=0.0, le=1.0, description="Model sampling temperature")
    timeout_seconds: int = Field(default=45, ge=5, le=300, description="Network and LLM timeout in seconds")
    max_retries: int = Field(default=2, ge=0, le=5, description="Automatic retry attempts on transient errors")

    @field_validator("api_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        if v not in PROVIDERS:
            raise ValueError(f"Unsupported provider '{v}'. Must be one of: {list(PROVIDERS.keys())}")
        return v

    @field_validator("temperature", mode="before")
    @classmethod
    def clamp_temp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    @classmethod
    def from_env(cls, api_provider: Optional[str] = None) -> "SystemConfig":
        """Build validated config from environment variables, .env, or .streamlit/secrets.toml."""
        key_vars = {"OpenRouter": "OPENROUTER_API_KEY", "OpenAI": "OPENAI_API_KEY", "Custom": "JARVIS_API_KEY"}
        provider = api_provider or os.getenv("JARVIS_PROVIDER")
        if not provider:
            provider = "OpenAI" if os.getenv("OPENAI_API_KEY") and not os.getenv("OPENROUTER_API_KEY") else "OpenRouter"
        provider = cls.validate_provider(provider)
        key = os.getenv(key_vars[provider]) or ""
        if not key:
            secrets_path = Path(".streamlit/secrets.toml")
            try:
                import tomllib

                with secrets_path.open("rb") as f:
                    secrets_data = tomllib.load(f)
                if not api_provider and not os.getenv("JARVIS_PROVIDER"):
                    if secrets_data.get("OPENAI_API_KEY") and not secrets_data.get("OPENROUTER_API_KEY"):
                        provider = "OpenAI"
                secret = secrets_data.get(key_vars[provider])
                if isinstance(secret, str):
                    key = secret
            except (OSError, tomllib.TOMLDecodeError):
                pass

        model = os.getenv("JARVIS_MODEL") or PROVIDERS[provider]["default_model"]
        base_url = os.getenv("JARVIS_BASE_URL") if provider == "Custom" else PROVIDERS[provider]["base_url"]
        return cls(api_provider=provider, api_key=key, model_name=model, base_url=base_url)
