"""Multi-agent orchestration over the RAG core.

Design: an explicit supervisor/state graph with named nodes —

    Intake & PII Redaction
        -> Router / Supervisor
        -> Retrieval Agent (hybrid search)
        -> Clinical Information Agent (grounded extractive answer)
        -> Coding & Billing Agent (ICD-10-style codes, only if retrieved)
        -> Safety & Compliance Agent (red flags, abstention, disclaimer)
        -> Summarizer

The core graph is pure Python (state is a plain dict, each node is a
method), so it runs and tests anywhere. ``app/graph_langgraph.py`` mirrors
the same nodes/edges with LangGraph's StateGraph when langgraph is
installed. Every run returns a trace and is kept in an in-memory run store
with an approval flag for high-risk (escalation) cases — the
human-in-the-loop checkpoint: a reviewer can approve/close a flagged run
via ``POST /runs/{run_id}/approve`` before anyone acts on it.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any

from app.adapters import LLMGenerator
from app.config import DISCLAIMER, settings
from app.pii import redact_pii
from app.rag import HybridRetriever, tokenize

State = dict[str, Any]

_RED_FLAGS = [
    "chest pain", "difficulty breathing", "can't breathe", "cannot breathe",
    "shortness of breath", "face drooping", "slurred speech", "stroke",
    "severe bleeding", "unconscious", "passed out", "suicidal",
    "kill myself", "anaphylaxis", "throat swelling", "seizure",
    "heart attack", "overdose",
]

_ROUTES: list[tuple[str, tuple[str, ...]]] = [
    ("coding_billing", ("icd", "code", "coding", "billing", "claim",
                        "prior authorization", "prior auth", "pre-authorization",
                        "reimbursement", "copay", "refund", "invoice")),
    ("operations", ("appointment", "schedule", "reschedule", "cancel",
                    "visiting hours", "parking", "check-in", "check in")),
    ("clinical_information", ("diabetes", "blood sugar", "medication",
                              "metformin", "discharge", "wound", "fever",
                              "diet", "insulin", "blood pressure", "asthma")),
]

_ICD10 = re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,4})?\b")


def classify_route(question: str) -> str:
    lowered = question.lower()
    for route, keywords in _ROUTES:
        if any(keyword in lowered for keyword in keywords):
            return route
    return "general_information"


def detect_red_flags(question: str) -> list[str]:
    lowered = question.lower()
    return [flag for flag in _RED_FLAGS if flag in lowered]


def extractive_answer(question: str, hits: list, max_sentences: int = 3) -> str:
    """Pick the sentences from retrieved chunks that best match the question.

    Keeps answers short and verbatim-grounded (every sentence is quoted
    from a cited chunk) instead of dumping whole chunks.
    """
    query_terms = set(tokenize(question))
    candidates: list[tuple[float, int, int, str]] = []
    for rank, hit in enumerate(hits[:3]):
        sentences = re.split(r"(?<=[.!?])\s+", hit.chunk.text)
        for position, sentence in enumerate(sentences):
            matched = len(query_terms & set(tokenize(sentence)))
            if matched:
                candidates.append((matched, -rank, -position, sentence.strip()))
    if not candidates:
        return " ".join(hit.chunk.text for hit in hits[:2])
    candidates.sort(reverse=True)
    picked: list[tuple[float, int, int, str]] = []
    for candidate in candidates:
        sentence = candidate[3].lower()
        # Overlapping chunks repeat sentence fragments; keep each fact once.
        if any(sentence in kept[3].lower() or kept[3].lower() in sentence
               for kept in picked):
            continue
        picked.append(candidate)
        if len(picked) == max_sentences:
            break
    chosen = sorted(picked, key=lambda c: (-c[1], -c[2]))
    return " ".join(sentence for *_meta, sentence in chosen)


class Orchestrator:
    """Supervisor graph + in-memory run store (checkpoint / approval)."""

    NODES = ("intake_pii", "supervisor_router", "retrieval",
             "clinical_information", "coding_billing",
             "safety_compliance", "summarizer")

    def __init__(self, retriever: HybridRetriever,
                 generator: LLMGenerator | None = None) -> None:
        self.retriever = retriever
        self.generator = generator or LLMGenerator()
        self.runs: dict[str, State] = {}

    # -- trace helper -----------------------------------------------------
    @staticmethod
    def _trace(state: State, node: str, action: str, detail: str,
               started: float) -> None:
        state["trace"].append({
            "node": node,
            "action": action,
            "detail": detail,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        })

    # -- nodes ------------------------------------------------------------
    def node_intake_pii(self, state: State) -> State:
        started = time.perf_counter()
        result = redact_pii(state["question"])
        state["redacted_question"] = result.text
        state["pii_redactions"] = result.counts
        self._trace(state, "intake_pii", "redact",
                    f"Removed {result.total} identifier(s): {result.counts or 'none'}",
                    started)
        return state

    def node_supervisor_router(self, state: State) -> State:
        started = time.perf_counter()
        state["route"] = classify_route(state["redacted_question"])
        self._trace(state, "supervisor_router", "route",
                    f"Intent classified as '{state['route']}'", started)
        return state

    def node_retrieval(self, state: State) -> State:
        started = time.perf_counter()
        hits = self.retriever.search(state["redacted_question"],
                                     top_k=state.get("top_k", settings.top_k))
        # Abstention gate: hybrid score AND real query-term coverage, so one
        # shared word cannot make an unrelated chunk look relevant.
        state["hits"] = [
            h for h in hits
            if h.score >= settings.min_score
            and (h.matched_terms >= 2 or h.coverage >= 0.5)
        ]
        state["all_hits"] = hits
        self._trace(
            state, "retrieval", "hybrid_search",
            f"{len(state['hits'])} chunk(s) above threshold "
            f"{settings.min_score} from {self.retriever.document_count} document(s)",
            started)
        return state

    def node_clinical_information(self, state: State) -> State:
        started = time.perf_counter()
        hits = state["hits"]
        if not hits:
            state["answer"] = ("I could not find that in the indexed documents, "
                               "so I won't guess. Try rephrasing, or ingest a "
                               "document that covers it.")
            state["grounded"] = False
            state["generation"] = "abstained"
        else:
            contexts = [h.chunk.text for h in hits[:2]]
            generated = self.generator.generate(state["redacted_question"], contexts)
            if generated:
                state["answer"] = generated
                state["generation"] = "llm_grounded"
            else:
                state["answer"] = extractive_answer(state["redacted_question"], hits)
                state["generation"] = "extractive"
            state["grounded"] = True
        state["citations"] = [h.as_dict() for h in hits]
        self._trace(state, "clinical_information", "answer",
                    f"Grounded={state['grounded']} via {state['generation']}",
                    started)
        return state

    def node_coding_billing(self, state: State) -> State:
        started = time.perf_counter()
        codes: list[dict] = []
        seen: set[str] = set()
        for hit in state["hits"]:
            for code in _ICD10.findall(hit.chunk.text):
                if code not in seen:
                    seen.add(code)
                    codes.append({
                        "code": code,
                        "source": hit.chunk.citation,
                        "confidence": round(min(0.95, 0.5 + hit.score), 2),
                        "note": "Suggested only because it appears in retrieved "
                                "synthetic text; verify before any real use.",
                    })
        # Only surface codes on coding/billing intent; other routes get none.
        state["suggested_codes"] = codes if state["route"] == "coding_billing" else []
        self._trace(state, "coding_billing", "extract_codes",
                    f"{len(state['suggested_codes'])} ICD-10-style code(s) "
                    "supported by retrieved text", started)
        return state

    def node_safety_compliance(self, state: State) -> State:
        started = time.perf_counter()
        flags = detect_red_flags(state["question"])
        state["red_flags"] = flags
        state["needs_human_approval"] = bool(flags)
        state["approved"] = False
        if flags:
            state["answer"] = (
                "This sounds urgent. Please call your local emergency number "
                "or go to the nearest emergency department now. I can't "
                "diagnose or assess symptoms, and waiting for a document "
                "answer is not safe here."
            )
            state["grounded"] = False
            state["generation"] = "safety_escalation"
            state["citations"] = []
            state["suggested_codes"] = []
        state["disclaimer"] = DISCLAIMER
        self._trace(state, "safety_compliance", "check",
                    f"Red flags: {flags or 'none'}; "
                    f"human approval required: {state['needs_human_approval']}",
                    started)
        return state

    def node_summarizer(self, state: State) -> State:
        started = time.perf_counter()
        if state["red_flags"]:
            summary = "Urgent-symptom escalation; no document answer given."
        elif state["grounded"]:
            sources = ", ".join(sorted({c["document"] for c in state["citations"]}))
            summary = (f"Answered from {sources} via {state['route']} route "
                       f"with {len(state['citations'])} citation(s).")
        else:
            summary = "Abstained: nothing relevant in the indexed documents."
        state["summary"] = summary
        self._trace(state, "summarizer", "summarize", summary, started)
        return state

    # -- graph execution ----------------------------------------------------
    def run(self, question: str, top_k: int | None = None) -> State:
        state: State = {
            "run_id": uuid.uuid4().hex[:12],
            "question": question,
            "top_k": top_k or settings.top_k,
            "trace": [],
        }
        for node in self.NODES:
            state = getattr(self, f"node_{node}")(state)
        self.runs[state["run_id"]] = state
        return state

    def approve(self, run_id: str) -> State | None:
        """Human-in-the-loop checkpoint: a reviewer closes a flagged run."""
        state = self.runs.get(run_id)
        if state is None:
            return None
        state["approved"] = True
        state["needs_human_approval"] = False
        return state


def public_result(state: State) -> dict:
    """API-safe view of a run (drops internal hit objects)."""
    return {
        "run_id": state["run_id"],
        "question": state["question"],
        "redacted_question": state["redacted_question"],
        "pii_redactions": state["pii_redactions"],
        "route": state["route"],
        "answer": state["answer"],
        "grounded": state["grounded"],
        "generation": state["generation"],
        "citations": state["citations"],
        "suggested_codes": state["suggested_codes"],
        "red_flags": state["red_flags"],
        "needs_human_approval": state["needs_human_approval"],
        "approved": state["approved"],
        "summary": state["summary"],
        "disclaimer": state["disclaimer"],
        "trace": state["trace"],
    }
