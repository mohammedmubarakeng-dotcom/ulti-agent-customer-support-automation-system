"""
Support Crew - Agent and Task definitions using CrewAI.
"""
import os
from pathlib import Path
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from customer_support_flow.tools import (
    SentimentAnalysisTool,
    RAGKnowledgeBaseTool,
    ZendeskMockTool,
)


@CrewBase
class SupportCrew:
    """
    Customer Support Optimization Crew.
    Three specialized agents working in sequence to analyze, retrieve, and respond.
    """

    agents_config = str(Path(__file__).parent / "config" / "agents.yaml")
    tasks_config = str(Path(__file__).parent / "config" / "tasks.yaml")

    # ──────────────────────────────────────────────
    # AGENTS
    # ──────────────────────────────────────────────

    @agent
    def ticket_analyzer(self) -> Agent:
        return Agent(
            config=self.agents_config["ticket_analyzer"],
            tools=[SentimentAnalysisTool()],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def knowledge_base_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["knowledge_base_agent"],
            tools=[RAGKnowledgeBaseTool()],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def ticket_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["ticket_manager"],
            tools=[ZendeskMockTool()],
            verbose=True,
            allow_delegation=False,
        )

    # ──────────────────────────────────────────────
    # TASKS
    # ──────────────────────────────────────────────

    @task
    def analyze_ticket_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_ticket_task"],
            agent=self.ticket_analyzer(),
        )

    @task
    def retrieve_knowledge_task(self) -> Task:
        return Task(
            config=self.tasks_config["retrieve_knowledge_task"],
            agent=self.knowledge_base_agent(),
            context=[self.analyze_ticket_task()],
        )

    @task
    def draft_response_task(self) -> Task:
        return Task(
            config=self.tasks_config["draft_response_task"],
            agent=self.ticket_manager(),
            context=[self.analyze_ticket_task(), self.retrieve_knowledge_task()],
        )

    # ──────────────────────────────────────────────
    # CREW
    # ──────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
