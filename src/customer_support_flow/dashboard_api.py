"""
Dashboard API Server
Provides REST endpoints for the interactive dashboard.
Simulates the full flow without requiring live LLM calls (demo mode).
"""
import json
import random
import datetime
import time
from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="CustomerSupportOptimizationCrew API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory state ──────────────────────────────────────────
TICKETS_DB = []
TICKET_COUNTER = 100

SAMPLE_TICKETS = [
    {
        "customer_name": "Sarah Johnson",
        "customer_email": "sarah.j@email.com",
        "subject": "Double charged on my account - URGENT",
        "message": "I am absolutely furious! I just checked my credit card statement and your company has charged me TWICE this month for my subscription. This is unacceptable and I need this resolved immediately. I want a full refund NOW. Order reference: ORD-2024-98123.",
    },
    {
        "customer_name": "Michael Chen",
        "customer_email": "m.chen@techcorp.com",
        "subject": "How do I enable 2FA on my account?",
        "message": "Hi there! I've been meaning to set up two-factor authentication on my account for a while now but I can't seem to find where the option is. I looked in Settings but didn't see it. Could you point me in the right direction? Thanks a lot!",
    },
    {
        "customer_name": "Emma Rodriguez",
        "customer_email": "emma.r@gmail.com",
        "subject": "App keeps crashing - can't do any work",
        "message": "The app has been crashing every time I try to open it since this morning. I've tried clearing cache and restarting but nothing works. I have an important deadline today and I can't access any of my projects. Chrome 120 on Windows 11. Please help ASAP.",
    },
    {
        "customer_name": "David Kim",
        "customer_email": "d.kim@startup.io",
        "subject": "API rate limit question",
        "message": "Hello! Could you tell me what the API rate limits are for the Pro plan? I'm building an integration and want to make sure I won't hit the limits during peak hours. Also, is there a way to request higher limits if needed? Thanks!",
    },
    {
        "customer_name": "Lisa Patel",
        "customer_email": "lpatel@enterprise.com",
        "subject": "Order tracking - package not received",
        "message": "I placed order #ORD-2024-45678 two weeks ago and I still haven't received it. The tracking page shows it was delivered but I definitely never got it. I've checked with my neighbors and no one has it. This is very frustrating. Please help.",
    },
]

# ── Models ───────────────────────────────────────────────────
class NewTicketRequest(BaseModel):
    customer_name: str
    customer_email: str
    subject: str
    message: str

class HITLDecision(BaseModel):
    ticket_id: str
    approved: bool
    feedback: Optional[str] = ""

# ── Simulation helpers ───────────────────────────────────────
def simulate_sentiment(message: str):
    """Rule-based sentiment simulation."""
    neg_words = ["furious", "frustrated", "angry", "terrible", "awful", "worst",
                 "unacceptable", "ridiculous", "never again", "scam", "demand",
                 "crashing", "broken", "not working", "useless"]
    pos_words = ["thank", "great", "love", "excellent", "amazing", "helpful",
                 "appreciate", "perfect", "wonderful", "fantastic"]
    neg_count = sum(1 for w in neg_words if w in message.lower())
    pos_count = sum(1 for w in pos_words if w in message.lower())

    if neg_count >= 2:
        score = round(random.uniform(-0.8, -0.4), 3)
        label = "NEGATIVE"
    elif neg_count == 1:
        score = round(random.uniform(-0.4, -0.1), 3)
        label = "NEGATIVE"
    elif pos_count >= 2:
        score = round(random.uniform(0.4, 0.8), 3)
        label = "POSITIVE"
    else:
        score = round(random.uniform(-0.1, 0.2), 3)
        label = "NEUTRAL"
    return label, score

def simulate_urgency(message: str, sentiment: str):
    high_words = ["urgent", "immediately", "asap", "now", "critical", "emergency",
                  "crashing", "can't access", "broken", "charged twice", "double charged"]
    med_words = ["problem", "issue", "error", "not working", "missing", "not received"]
    msg_lower = message.lower()
    if any(w in msg_lower for w in high_words) or sentiment == "NEGATIVE":
        return "High"
    elif any(w in msg_lower for w in med_words):
        return "Medium"
    return "Low"

def simulate_category(subject: str, message: str):
    text = (subject + " " + message).lower()
    if any(w in text for w in ["charge", "billing", "refund", "payment", "invoice", "subscription"]):
        return "Billing"
    elif any(w in text for w in ["crash", "error", "bug", "not working", "broken", "app"]):
        return "Technical"
    elif any(w in text for w in ["login", "password", "account", "2fa", "security", "access"]):
        return "Account"
    elif any(w in text for w in ["order", "shipping", "deliver", "track", "package"]):
        return "Shipping"
    elif any(w in text for w in ["api", "rate limit", "integration", "webhook"]):
        return "API/Developer"
    return "General"

def simulate_rag(message: str):
    """Return mock RAG results."""
    faq_path = Path(__file__).parent.parent.parent.parent / "knowledge_base" / "faq.txt"
    docs = []
    if faq_path.exists():
        with open(faq_path) as f:
            content = f.read()
        query_words = set(message.lower().split())
        sections = content.split("Q:")
        scored = []
        for s in sections[1:]:
            lines = s.strip().split("\n")
            full = s.lower()
            score = sum(1 for w in query_words if w in full)
            if score > 0:
                scored.append((score, "Q:" + s[:400]))
        scored.sort(reverse=True)
        docs = [{"content": d, "score": round(s/10, 2)} for s, d in scored[:3]]
    return docs

def build_draft(customer_name: str, subject: str, message: str, sentiment: str, urgency: str, docs: list):
    """Build a realistic draft response."""
    top_doc = docs[0]["content"] if docs else ""
    # Extract the answer part
    answer_part = ""
    if top_doc and "A:" in top_doc:
        answer_part = top_doc.split("A:")[1].strip()[:400]

    if sentiment == "NEGATIVE":
        opening = f"Dear {customer_name},\n\nThank you for reaching out, and I sincerely apologize for the frustration this has caused you. Your experience is not acceptable and I want to make this right immediately."
    elif urgency == "High":
        opening = f"Dear {customer_name},\n\nThank you for contacting us. I understand this is time-sensitive and I'm treating your case as a priority."
    else:
        opening = f"Hi {customer_name},\n\nThank you for reaching out to our support team! I'd be happy to help you with your inquiry."

    body = f"\n\nRegarding your inquiry about: \"{subject}\"\n\n"
    if answer_part:
        body += f"{answer_part}\n\n"
    else:
        body += "Our team is looking into this and will provide a resolution shortly. "

    closing = "If you have any further questions or this doesn't fully resolve your issue, please don't hesitate to reply and I'll personally ensure your case receives the attention it deserves.\n\nBest regards,\nCustomer Support Team\nAcmeCorp | support@acmecorp.com | 1-800-ACME-CORP"

    return opening + body + closing

# ── API Routes ───────────────────────────────────────────────

@app.get("/api/stats")
def get_stats():
    total = len(TICKETS_DB)
    if total == 0:
        return {"total": 0, "by_urgency": {}, "by_sentiment": {}, "by_status": {}, "hitl_count": 0, "avg_process_time": 0}

    by_urgency = {}
    by_sentiment = {}
    by_status = {}
    hitl_count = 0
    total_time = 0

    for t in TICKETS_DB:
        by_urgency[t["urgency"]] = by_urgency.get(t["urgency"], 0) + 1
        by_sentiment[t["sentiment"]] = by_sentiment.get(t["sentiment"], 0) + 1
        by_status[t["status"]] = by_status.get(t["status"], 0) + 1
        if t.get("requires_hitl"):
            hitl_count += 1
        total_time += t.get("process_time_ms", 0)

    return {
        "total": total,
        "by_urgency": by_urgency,
        "by_sentiment": by_sentiment,
        "by_status": by_status,
        "hitl_count": hitl_count,
        "avg_process_time": round(total_time / total, 0) if total else 0,
        "auto_resolved": by_status.get("draft_created", 0),
        "escalated": by_status.get("escalated_to_human", 0),
        "pending_hitl": by_status.get("awaiting_approval", 0),
    }

@app.get("/api/tickets")
def get_tickets():
    return list(reversed(TICKETS_DB))

@app.get("/api/tickets/{ticket_id}")
def get_ticket(ticket_id: str):
    ticket = next((t for t in TICKETS_DB if t["ticket_id"] == ticket_id), None)
    if not ticket:
        raise HTTPException(404, "Ticket not found")
    return ticket

@app.post("/api/tickets")
def create_ticket(req: NewTicketRequest):
    global TICKET_COUNTER
    TICKET_COUNTER += 1
    ticket_id = f"TKT-{TICKET_COUNTER:03d}"

    start_time = time.time()

    # Simulate processing
    sentiment, sentiment_score = simulate_sentiment(req.message)
    urgency = simulate_urgency(req.message, sentiment)
    category = simulate_category(req.subject, req.message)
    requires_hitl = (sentiment == "NEGATIVE" or urgency == "High")
    docs = simulate_rag(req.message)
    draft = build_draft(req.customer_name, req.subject, req.message, sentiment, urgency, docs)

    process_time = round((time.time() - start_time) * 1000 + random.uniform(800, 2400), 0)

    zendesk_id = f"ZD-{random.randint(100000, 999999)}"
    status = "awaiting_approval" if requires_hitl else "draft_created"

    ticket = {
        "ticket_id": ticket_id,
        "customer_name": req.customer_name,
        "customer_email": req.customer_email,
        "subject": req.subject,
        "message": req.message,
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "urgency": urgency,
        "category": category,
        "requires_hitl": requires_hitl,
        "rag_docs": docs,
        "draft_response": draft,
        "status": status,
        "zendesk_id": zendesk_id,
        "process_time_ms": process_time,
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
        "hitl_decision": None,
        "hitl_feedback": "",
        "flow_steps": [
            {"step": "receive_ticket", "status": "complete", "time_ms": 10},
            {"step": "analyze_sentiment", "status": "complete", "time_ms": round(process_time * 0.3)},
            {"step": "rag_retrieval", "status": "complete", "time_ms": round(process_time * 0.3)},
            {"step": "hitl_gate", "status": "complete" if not requires_hitl else "waiting", "time_ms": 5},
            {"step": "draft_response", "status": "complete" if not requires_hitl else "pending", "time_ms": round(process_time * 0.35) if not requires_hitl else 0},
            {"step": "zendesk_log", "status": "complete" if not requires_hitl else "pending", "time_ms": 50 if not requires_hitl else 0},
        ]
    }

    TICKETS_DB.append(ticket)
    return ticket

@app.post("/api/tickets/{ticket_id}/hitl")
def hitl_decision(ticket_id: str, decision: HITLDecision):
    ticket = next((t for t in TICKETS_DB if t["ticket_id"] == ticket_id), None)
    if not ticket:
        raise HTTPException(404, "Ticket not found")

    ticket["hitl_decision"] = decision.approved
    ticket["hitl_feedback"] = decision.feedback

    if decision.approved:
        ticket["status"] = "draft_created"
        ticket["flow_steps"][4]["status"] = "complete"
        ticket["flow_steps"][5]["status"] = "complete"
    else:
        ticket["status"] = "escalated_to_human"
        ticket["flow_steps"][4]["status"] = "skipped"
        ticket["flow_steps"][5]["status"] = "skipped"

    return ticket

@app.post("/api/demo/load-samples")
def load_samples():
    """Load the sample tickets for demo purposes."""
    global TICKET_COUNTER
    created = []
    for sample in SAMPLE_TICKETS:
        req = NewTicketRequest(**sample)
        ticket = create_ticket(req)
        created.append(ticket["ticket_id"])
    return {"loaded": created}

@app.get("/api/knowledge-base/search")
def search_kb(q: str):
    docs = simulate_rag(q)
    return {"query": q, "results": docs}

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}
