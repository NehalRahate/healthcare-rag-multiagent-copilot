from app.agents import Orchestrator, classify_route, public_result
from app.rag import HybridRetriever
from app.seed import load_sample_documents


def make_orchestrator() -> Orchestrator:
    retriever = HybridRetriever()
    load_sample_documents(retriever)
    return Orchestrator(retriever)


def test_grounded_answer_with_citations_and_trace():
    result = public_result(make_orchestrator().run(
        "How long does a standard prior authorization decision take?"))
    assert result["grounded"] is True
    assert result["citations"]
    assert result["citations"][0]["document"] == "prior_authorization_policy.txt"
    assert [step["node"] for step in result["trace"]] == list(Orchestrator.NODES)
    assert "not medical advice" in result["disclaimer"]


def test_abstains_when_not_in_documents():
    result = public_result(make_orchestrator().run(
        "What is the hospital cafeteria menu for Sunday?"))
    assert result["grounded"] is False
    assert result["citations"] == []


def test_safety_escalation_and_approval_flag():
    orchestrator = make_orchestrator()
    state = orchestrator.run("I have chest pain and difficulty breathing")
    result = public_result(state)
    assert result["red_flags"]
    assert result["needs_human_approval"] is True
    assert "emergency" in result["answer"].lower()
    assert result["citations"] == []
    approved = orchestrator.approve(state["run_id"])
    assert approved["approved"] is True
    assert approved["needs_human_approval"] is False


def test_coding_agent_only_suggests_retrieved_codes():
    result = public_result(make_orchestrator().run(
        "What is the ICD-10 code for type 2 diabetes in the policy?"))
    assert result["route"] == "coding_billing"
    codes = {c["code"] for c in result["suggested_codes"]}
    assert "E11.9" in codes


def test_router_classification():
    assert classify_route("What is the ICD-10 code for asthma?") == "coding_billing"
    assert classify_route("How do I reschedule my appointment?") == "operations"
    assert classify_route("Why is metformin taken with food?") == "clinical_information"


def test_pii_in_question_is_redacted():
    result = public_result(make_orchestrator().run(
        "My email is jane@example.com, when is my follow-up after discharge?"))
    assert "jane@example.com" not in result["redacted_question"]
    assert result["pii_redactions"].get("email") == 1
