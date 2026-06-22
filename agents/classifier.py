from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import AgentState
import json
import re

llm = ChatOllama(model="llama3.2", temperature=0)

SYSTEM_PROMPT = """You are a QA expert classifying software test failures.

RULES:
- failed_testcase = the TEST CODE is wrong (bad locator, wrong assertion, missing wait, wrong test logic)
- bug = the TEST CODE is correct but the APPLICATION behaves incorrectly

EXAMPLES:
- ElementNotFound → usually failed_testcase (wrong locator)
- AssertionError where expected != actual AND test logic is correct → bug
- TimeoutException with short wait → failed_testcase
- 500 Server Error → bug
- StaleElementReference → failed_testcase (test order wrong)
- Wrong redirect after valid login → bug

You MUST respond in this exact JSON only, no other text:
{"classification": "failed_testcase", "confidence": 0.9, "reason": "wrong locator used"}

or

{"classification": "bug", "confidence": 0.85, "reason": "server returns 500 on valid request"}"""

def classifier_node(state: AgentState) -> AgentState:
    print("--- CLASSIFIER AGENT RUNNING ---")

    user_message = f"""
TESTCASE LOGS:
{state['testcase_logs']}

TESTCASE DESCRIPTION:
{state['testcase_description']}

TESTCASE CODE:
{state['testcase_code']}

Classify this issue.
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

        state['classification'] = result.get('classification', 'failed_testcase')
        state['classification_confidence'] = result.get('confidence', 0.5)
        print(f"Classification: {state['classification']} (confidence: {state['classification_confidence']})")

    except json.JSONDecodeError:
        print(f"JSON parse failed, raw: {raw}")
        if 'bug' in raw.lower():
            state['classification'] = 'bug'
        else:
            state['classification'] = 'failed_testcase'
        state['classification_confidence'] = 0.5

    return state