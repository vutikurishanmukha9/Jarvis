"""
Unit tests for Career & ATS Sub-Agent tools.
"""

from src.modules.career import (
    calculate_deep_ats_metrics,
    extract_candidate_skills,
    get_career_tools,
    get_salary_and_role_estimate,
)


def test_career_tools_collection() -> None:
    """Ensure get_career_tools returns functional LangChain structured tools."""
    tools = get_career_tools()
    assert len(tools) >= 3
    tool_names = [t.name for t in tools]
    assert "analyze_resume_and_ats" in tool_names
    assert "extract_candidate_skills" in tool_names
    assert "predict_career_salary_and_role" in tool_names


def test_extract_candidate_skills_real_text() -> None:
    """Test extracting technical and soft skills from resume text."""
    sample_resume = (
        "Senior Python Engineer with 6 years of experience in Django, FastAPI, Docker, Kubernetes, "
        "PostgreSQL, React, and Agile team leadership."
    )
    result = extract_candidate_skills.invoke({"text": sample_resume})
    assert isinstance(result, str)
    assert "Python" in result or "FastAPI" in result or "Docker" in result or "Skills" in result


def test_calculate_deep_ats_metrics_calculation() -> None:
    """Test ATS metric computation against job requirements."""
    resume_text = "Experienced with Python, SQL, AWS cloud infrastructure, CI/CD pipelines, and PyTest."
    jd_text = "Looking for a Python developer proficient in SQL, AWS, and Kubernetes."

    metrics = calculate_deep_ats_metrics(resume_text, jd_text)
    assert isinstance(metrics, dict)
    assert "ats_score" in metrics
    assert 0.0 <= float(metrics["ats_score"]) <= 100.0
    assert metrics["sub_scores"]["skill_match"] > 0
    assert any(item["keyword"] == "python" for item in metrics["matched_keywords"])
    assert "kubernetes" in {word for group in metrics["missing_keywords"].values() for word in group}


def test_get_salary_and_role_estimate_logic(monkeypatch) -> None:
    """Check the tool's formatting and range using a known model result."""
    monkeypatch.setattr(
        "src.modules.career.career_bridge.analyze_resume",
        lambda _: ("Python Developer", [], 2_000_000, {"features": {"years_experience": 5}}),
    )
    resume = "Senior Python Developer with 5 years experience in machine learning, PyTorch, and distributed systems."
    estimate = get_salary_and_role_estimate(resume_text=resume)
    assert estimate["job_title"] == "Python Developer"
    assert estimate["experience_years"] == 5
    assert estimate["salary_estimate"]["range"] == {"min": 1_700_000, "max": 2_300_000}
