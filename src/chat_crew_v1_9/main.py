#!/usr/bin/env python
import sys
import warnings

from chat_crew_v1_9.crew import ChatCrewV19

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")


def run():
    """
    Run the crew with a sample message (for local testing).
    In AMP, kickoff is called with the user's chat message as {message}.
    """
    inputs = {
        "message": "Hello! What can you help me with?",
    }

    try:
        result = ChatCrewV19().crew().kickoff(inputs=inputs)
        print(result)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "message": "Hello! What can you help me with?",
    }
    try:
        ChatCrewV19().crew().train(
            n_iterations=int(sys.argv[1]),
            filename=sys.argv[2],
            inputs=inputs,
        )
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        ChatCrewV19().crew().replay(task_id=sys.argv[1])
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "message": "Hello! What can you help me with?",
    }
    try:
        ChatCrewV19().crew().test(
            n_iterations=int(sys.argv[1]),
            eval_llm=sys.argv[2],
            inputs=inputs,
        )
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")


def run_with_trigger():
    """
    Run the crew with a trigger payload (used by AMP automations/webhooks).
    The trigger payload is expected to contain a 'message' key.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument.")

    inputs = {
        "crewai_trigger_payload": trigger_payload,
        "message": trigger_payload.get("message", ""),
    }

    try:
        result = ChatCrewV19().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")
