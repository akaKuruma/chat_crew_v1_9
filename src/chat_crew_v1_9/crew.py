from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent


@CrewBase
class ChatCrewV19():
    """ChatCrewV19 crew — a simple conversational crew for CrewAI AMP chat."""

    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def chat_assistant(self) -> Agent:
        return Agent(
            config=self.agents_config['chat_assistant'],  # type: ignore[index]
            verbose=True,
        )

    @task
    def chat_task(self) -> Task:
        return Task(
            config=self.tasks_config['chat_task'],  # type: ignore[index]
        )

    @crew
    def crew(self) -> Crew:
        """Creates the ChatCrewV19 crew."""
        return Crew(
            agents=self.agents,   # populated by @agent decorators
            tasks=self.tasks,     # populated by @task decorators
            process=Process.sequential,
            verbose=True,
        )
