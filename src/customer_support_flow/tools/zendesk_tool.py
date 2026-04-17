"""
Mock Ticketing System API Tool
Simulates Zendesk/Freshdesk API calls for logging ticket updates.
In production, replace with actual API credentials and endpoints.
"""
import json
import random
import datetime
from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

# In-memory ticket log (simulates database)
TICKET_LOG = []


class TicketUpdateInput(BaseModel):
    ticket_id: str = Field(description="The ticket ID to update")
    status: str = Field(description="New status: 'draft_created', 'pending_review', 'sent', 'escalated'")
    draft_response: str = Field(description="The draft response content to log")
    urgency: str = Field(default="Medium", description="Ticket urgency level")
    internal_notes: str = Field(default="", description="Internal notes for the support team")


class ZendeskMockTool(BaseTool):
    name: str = "Zendesk Ticket Manager"
    description: str = (
        "Mock API integration with Zendesk ticketing system. "
        "Logs draft responses, updates ticket status, and records internal notes. "
        "Use this after drafting a response to officially log it in the ticketing system."
    )
    args_schema: Type[BaseModel] = TicketUpdateInput

    def _run(
        self,
        ticket_id: str,
        status: str,
        draft_response: str,
        urgency: str = "Medium",
        internal_notes: str = ""
    ) -> str:
        # Simulate API latency (mocked)
        zendesk_ticket_id = f"ZD-{random.randint(100000, 999999)}"
        timestamp = datetime.datetime.utcnow().isoformat() + "Z"

        # Mock API payload (what would be sent to Zendesk)
        api_payload = {
            "ticket": {
                "id": ticket_id,
                "zendesk_id": zendesk_ticket_id,
                "status": status,
                "priority": urgency.lower(),
                "updated_at": timestamp,
                "comment": {
                    "body": draft_response,
                    "public": False,  # Internal note until approved
                    "author_id": "ai_agent_001"
                },
                "tags": ["ai_drafted", f"urgency_{urgency.lower()}"],
                "custom_fields": [
                    {"id": "sentiment_analyzed", "value": True},
                    {"id": "rag_retrieved", "value": True},
                    {"id": "hitl_required", "value": urgency == "High"}
                ]
            }
        }

        if internal_notes:
            api_payload["ticket"]["internal_notes"] = internal_notes

        # Log to in-memory store
        log_entry = {
            "log_id": f"LOG-{len(TICKET_LOG) + 1:04d}",
            "ticket_id": ticket_id,
            "zendesk_id": zendesk_ticket_id,
            "action": f"Draft response created for ticket #{ticket_id}",
            "status": status,
            "timestamp": timestamp,
            "agent": "CustomerSupportOptimizationCrew v1.0",
            "payload_size_bytes": len(json.dumps(api_payload))
        }
        TICKET_LOG.append(log_entry)

        # Mock API response
        response = {
            "success": True,
            "message": f"Draft response created for ticket #{ticket_id}",
            "zendesk_ticket_id": zendesk_ticket_id,
            "status_updated_to": status,
            "timestamp": timestamp,
            "log_entry": log_entry,
            "api_endpoint": f"POST https://yourcompany.zendesk.com/api/v2/tickets/{ticket_id}.json",
            "response_code": 200,
            "note": "[MOCK] This is a simulated Zendesk API call. Replace with real credentials for production."
        }

        print(f"\n[ZENDESK MOCK] ✓ Draft response created for ticket #{ticket_id} | Status: {status}")

        return json.dumps(response, indent=2)


def get_ticket_log() -> list:
    """Return all logged ticket actions."""
    return TICKET_LOG
