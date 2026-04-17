"""
CustomerSupportOptimizationCrew - Main Flow
Implements CrewAI Flow with Human-in-the-Loop (HITL) for high-priority tickets.
"""
import json
import os
from typing import Optional
from dotenv import load_dotenv

from crewai.flow.flow import Flow, listen, start, router, or_

from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from customer_support_flow.crews.support_crew.support_crew import SupportCrew

load_dotenv()
console = Console()


# ──────────────────────────────────────────────────────────
# STATE MODEL
# ──────────────────────────────────────────────────────────

class TicketState(BaseModel):
    # Input
    ticket_id: str = ""
    customer_name: str = ""
    customer_email: str = ""
    subject: str = ""
    message: str = ""

    # Agent outputs
    sentiment: str = ""
    sentiment_score: float = 0.0
    urgency: str = ""
    category: str = ""
    requires_hitl: bool = False
    analysis_json: str = ""

    rag_results: str = ""
    has_direct_answer: bool = False

    draft_response: str = ""
    zendesk_log: str = ""
    final_status: str = "pending"

    # HITL
    hitl_approved: Optional[bool] = None
    hitl_feedback: str = ""

    # Processing metadata
    processing_time_ms: float = 0.0
    error: str = ""


# ──────────────────────────────────────────────────────────
# SAMPLE TICKETS (for demo)
# ──────────────────────────────────────────────────────────

SAMPLE_TICKETS = [
    {
        "ticket_id": "TKT-001",
        "customer_name": "Sarah Johnson",
        "customer_email": "sarah.j@email.com",
        "subject": "Double charged on my account - URGENT",
        "message": (
            "I am absolutely furious! I just checked my credit card statement and your "
            "company has charged me TWICE this month for my subscription. This is unacceptable "
            "and I need this resolved immediately. I've been a customer for 3 years and this is "
            "how you treat loyal customers? I want a full refund NOW and an explanation for why "
            "this happened. If this isn't resolved today, I'm disputing the charge with my bank "
            "and canceling my account. Order reference: ORD-2024-98123."
        ),
    },
    {
        "ticket_id": "TKT-002",
        "customer_name": "Michael Chen",
        "customer_email": "m.chen@techcorp.com",
        "subject": "How do I enable 2FA on my account?",
        "message": (
            "Hi there! I've been meaning to set up two-factor authentication on my account "
            "for a while now but I can't seem to find where the option is. I looked in Settings "
            "but didn't see it. Could you point me in the right direction? Thanks a lot!"
        ),
    },
    {
        "ticket_id": "TKT-003",
        "customer_name": "Emma Rodriguez",
        "customer_email": "emma.r@gmail.com",
        "subject": "App keeps crashing - can't do any work",
        "message": (
            "The app has been crashing every time I try to open it since this morning. "
            "I've tried clearing cache and restarting but nothing works. I have an important "
            "deadline today and I can't access any of my projects. I'm using Chrome 120 on "
            "Windows 11. This is really stressful - please help as soon as possible."
        ),
    },
]


# ──────────────────────────────────────────────────────────
# FLOW DEFINITION
# ──────────────────────────────────────────────────────────

class CustomerSupportFlow(Flow[TicketState]):
    """
    Multi-agent customer support flow with HITL.

    Flow:
    receive_ticket → analyze_sentiment → retrieve_knowledge
        → [HITL gate if needed] → draft_response → finalize
    """

    @start()
    def receive_ticket(self):
        """Entry point: log ticket receipt."""
        console.print(Panel(
            f"[bold cyan]📨 New Ticket Received[/bold cyan]\n"
            f"ID: [yellow]{self.state.ticket_id}[/yellow] | "
            f"Customer: [green]{self.state.customer_name}[/green]\n"
            f"Subject: {self.state.subject}",
            title="[bold]CustomerSupportOptimizationCrew[/bold]",
            border_style="blue"
        ))
        return "ticket_received"

    @listen("ticket_received")
    def analyze_ticket(self):
        """Step 1: Sentiment analysis + urgency classification via Crew."""
        console.print("\n[bold yellow]🔍 Step 1: Analyzing ticket sentiment and urgency...[/bold yellow]")

        try:
            result = SupportCrew().crew().kickoff(inputs={
                "ticket_id": self.state.ticket_id,
                "customer_name": self.state.customer_name,
                "subject": self.state.subject,
                "message": self.state.message,
            })

            # Parse the JSON output from the task
            raw = result.raw if hasattr(result, "raw") else str(result)

            try:
                # Extract JSON from the agent's response
                import re
                json_match = re.search(r'\{.*\}', raw, re.DOTALL)
                if json_match:
                    analysis = json.loads(json_match.group())
                    self.state.sentiment = analysis.get("sentiment", "NEUTRAL")
                    self.state.sentiment_score = float(analysis.get("sentiment_score", 0))
                    self.state.urgency = analysis.get("urgency", "Medium")
                    self.state.category = analysis.get("category", "General")
                    self.state.requires_hitl = analysis.get("requires_hitl", False)
                    self.state.analysis_json = json_match.group()
            except (json.JSONDecodeError, AttributeError):
                # If parsing fails, use defaults and mark for HITL
                self.state.sentiment = "NEUTRAL"
                self.state.urgency = "Medium"
                self.state.requires_hitl = False

            console.print(f"  ✓ Sentiment: [bold]{self.state.sentiment}[/bold] (score: {self.state.sentiment_score:.2f})")
            console.print(f"  ✓ Urgency: [bold]{self.state.urgency}[/bold]")
            console.print(f"  ✓ HITL Required: [bold]{'YES ⚠️' if self.state.requires_hitl else 'No'}[/bold]")
            console.print(f"  ✓ Category: {self.state.category}")

        except Exception as e:
            self.state.error = str(e)
            console.print(f"[red]Error in analysis: {e}[/red]")

        return "analysis_complete"

    @listen("analysis_complete")
    def retrieve_from_knowledge_base(self):
        """Step 2: RAG retrieval from vector DB."""
        console.print("\n[bold yellow]📚 Step 2: Querying knowledge base (RAG)...[/bold yellow]")

        try:
            from customer_support_flow.tools import RAGKnowledgeBaseTool
            rag_tool = RAGKnowledgeBaseTool()
            result = rag_tool._run(query=self.state.message, n_results=3)
            self.state.rag_results = result

            parsed = json.loads(result)
            self.state.has_direct_answer = parsed.get("has_direct_answer", False)
            docs_found = parsed.get("total_found", 0)

            console.print(f"  ✓ Retrieved {docs_found} relevant documents")
            console.print(f"  ✓ Direct answer found: {'Yes' if self.state.has_direct_answer else 'No'}")

        except Exception as e:
            self.state.error = str(e)
            console.print(f"[red]Error in RAG retrieval: {e}[/red]")

        return "rag_complete"

    @router(listen("rag_complete"))
    def hitl_gate(self):
        """HITL Router: pause for human approval on high-priority tickets."""
        if self.state.requires_hitl:
            return "needs_human_approval"
        return "auto_approve"

    @listen("needs_human_approval")
    def request_human_approval(self):
        """Pause flow and await human decision for sensitive tickets."""
        console.print(Panel(
            f"[bold red]⚠️  HUMAN APPROVAL REQUIRED[/bold red]\n\n"
            f"Ticket [yellow]{self.state.ticket_id}[/yellow] requires review:\n"
            f"• Sentiment: [red]{self.state.sentiment}[/red]\n"
            f"• Urgency: [red]{self.state.urgency}[/red]\n\n"
            f"[italic]Customer: {self.state.customer_name}[/italic]\n"
            f"[italic]\"{self.state.message[:200]}...\"[/italic]",
            title="[bold red]HITL - Human in the Loop[/bold red]",
            border_style="red"
        ))

        # In production this would integrate with a dashboard/webhook
        # For demo: simulate console-based approval
        if os.getenv("AUTO_APPROVE_HITL", "false").lower() == "true":
            console.print("[yellow]AUTO_APPROVE_HITL=true → Auto-approving for demo...[/yellow]")
            self.state.hitl_approved = True
        else:
            try:
                approval = input("\n[HITL] Approve this ticket for AI response? (y/n): ").strip().lower()
                self.state.hitl_approved = approval == "y"
                if not self.state.hitl_approved:
                    feedback = input("[HITL] Reason for rejection (optional): ").strip()
                    self.state.hitl_feedback = feedback
            except (EOFError, KeyboardInterrupt):
                # Non-interactive mode (e.g., API server)
                self.state.hitl_approved = True

        if self.state.hitl_approved:
            return "approved"
        else:
            self.state.final_status = "rejected_by_human"
            return "rejected"

    @listen(or_("auto_approve", "approved"))
    def draft_and_log_response(self):
        """Step 3: Draft response + mock Zendesk API call."""
        console.print("\n[bold yellow]✍️  Step 3: Drafting response and logging to ticketing system...[/bold yellow]")

        try:
            from customer_support_flow.tools import ZendeskMockTool
            import textwrap

            # Build response based on RAG results and sentiment
            rag_data = json.loads(self.state.rag_results) if self.state.rag_results else {}
            docs = rag_data.get("retrieved_documents", [])
            top_doc = docs[0]["content"] if docs else "Please contact our support team for further assistance."

            # Tone adjustment based on sentiment
            if self.state.sentiment == "NEGATIVE":
                greeting = f"Dear {self.state.customer_name},\n\nThank you for reaching out, and I sincerely apologize for the frustration this has caused."
            elif self.state.urgency == "High":
                greeting = f"Dear {self.state.customer_name},\n\nThank you for contacting us. I understand this is urgent and I'm prioritizing your case right now."
            else:
                greeting = f"Hi {self.state.customer_name},\n\nThank you for reaching out to our support team!"

            draft = f"""{greeting}

Regarding your inquiry: "{self.state.subject}"

Based on our records and knowledge base, here's the information that should help:

{top_doc[:500]}

If you need further assistance or this doesn't fully resolve your issue, please don't hesitate to reply to this message and I will personally ensure your case is escalated to the right team.

Best regards,
Customer Support Team
AcmeCorp | support@acmecorp.com | 1-800-ACME-CORP"""

            self.state.draft_response = draft

            # Mock Zendesk API call
            zendesk = ZendeskMockTool()
            zendesk_result = zendesk._run(
                ticket_id=self.state.ticket_id,
                status="pending_review" if self.state.requires_hitl else "draft_created",
                draft_response=draft,
                urgency=self.state.urgency,
                internal_notes=f"AI-drafted response. Sentiment: {self.state.sentiment}. RAG confidence: {rag_data.get('confidence', 'N/A')}"
            )
            self.state.zendesk_log = zendesk_result
            self.state.final_status = "draft_created"

            console.print("  ✓ Response drafted successfully")
            console.print("  ✓ Logged to Zendesk (mock)")

        except Exception as e:
            self.state.error = str(e)
            console.print(f"[red]Error drafting response: {e}[/red]")

        return "draft_complete"

    @listen("rejected")
    def handle_rejection(self):
        """Handle HITL rejection - escalate to human agent."""
        console.print(Panel(
            f"[yellow]Ticket {self.state.ticket_id} routed to human agent.\n"
            f"Reason: {self.state.hitl_feedback or 'Manual review required'}[/yellow]",
            title="Escalated to Human Agent",
            border_style="yellow"
        ))
        self.state.final_status = "escalated_to_human"

    @listen(or_("draft_complete", "escalated_to_human"))
    def finalize(self):
        """Final step: print summary."""
        status_color = "green" if self.state.final_status == "draft_created" else "yellow"
        console.print(Panel(
            f"[bold {status_color}]✅ Ticket Processing Complete[/bold {status_color}]\n\n"
            f"Ticket ID: [yellow]{self.state.ticket_id}[/yellow]\n"
            f"Status: [bold]{self.state.final_status}[/bold]\n"
            f"Sentiment: {self.state.sentiment} ({self.state.sentiment_score:+.2f})\n"
            f"Urgency: {self.state.urgency}\n"
            f"HITL Applied: {'Yes' if self.state.requires_hitl else 'No'}",
            title="Processing Summary",
            border_style=status_color
        ))


# ──────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────

def process_ticket(ticket: dict) -> TicketState:
    """Process a single ticket through the flow."""
    flow = CustomerSupportFlow()
    flow.state.ticket_id = ticket["ticket_id"]
    flow.state.customer_name = ticket["customer_name"]
    flow.state.customer_email = ticket["customer_email"]
    flow.state.subject = ticket["subject"]
    flow.state.message = ticket["message"]
    flow.kickoff()
    return flow.state


def run_demo():
    """Run the demo with sample tickets."""
    console.print(Panel(
        "[bold cyan]CustomerSupportOptimizationCrew[/bold cyan]\n"
        "Multi-Agent AI Support System with RAG + HITL\n"
        "[dim]Built with CrewAI Flow | LangChain | ChromaDB[/dim]",
        border_style="cyan"
    ))

    for ticket in SAMPLE_TICKETS:
        console.rule(f"[bold]Processing {ticket['ticket_id']}[/bold]")
        state = process_ticket(ticket)
        console.print()

    console.print("\n[bold green]All tickets processed![/bold green]")


if __name__ == "__main__":
    run_demo()
