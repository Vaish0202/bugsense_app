from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import AgentState
import json
import re

llm = ChatOllama(model="llama3.2", temperature=0)

SYSTEM_PROMPT = """You are a senior software engineer and QA expert.
Given a failing test case, provide specific actionable code fixes.

You MUST respond in this exact JSON only, no other text:
{
  "improved_code": "complete corrected test code here",
  "changes_made": ["change 1", "change 2"],
  "best_practices": ["practice 1", "practice 2"],
  "alternative_approaches": [
    {
      "name": "approach name",
      "code": "alternative code",
      "when_to_use": "scenario"
    }
  ],
  "resources": ["concept or link 1", "concept or link 2"]
}"""

def code_suggestions_node(state: AgentState) -> AgentState:
    print("--- CODE SUGGESTIONS AGENT RUNNING ---")

    current_output = state.get('final_output', {})

    user_message = f"""
ORIGINAL FAILING CODE:
{state['testcase_code']}

TEST LOGS:
{state['testcase_logs']}

ANALYSIS TYPE: {state.get('analysis_type', 'bad_coding_practice')}
ROOT CAUSE: {current_output.get('root_cause', 'Not identified')}

Provide improved code and best practices.
"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    try:
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
        else:
            result = json.loads(raw)

        state['code_suggestions'] = result.get('alternative_approaches', [])
        state['final_output'] = {
            **current_output,
            "improved_code": result.get('improved_code', ''),
            "changes_made": result.get('changes_made', []),
            "best_practices": result.get('best_practices', []),
            "alternative_approaches": result.get('alternative_approaches', []),
            "resources": result.get('resources', []),
            "action": "suggestions_provided"
        }
        print(f"Changes: {len(result.get('changes_made', []))}, Alternatives: {len(result.get('alternative_approaches', []))}")

    except json.JSONDecodeError:
        print(f"JSON parse failed. Raw: {raw}")
        state['code_suggestions'] = []
        state['final_output'] = {
            **current_output,
            "improved_code": raw,
            "changes_made": [],
            "best_practices": [],
            "alternative_approaches": [],
            "resources": [],
            "action": "suggestions_provided"
        }

    return state