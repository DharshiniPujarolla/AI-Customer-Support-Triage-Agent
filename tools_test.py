import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from tools import get_order_status, refund_calculation, order_eligibility_status

from tools import customer_support_tools

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Check the status of order 1025, and tell me if it is eligible for a refund, if it eligible for refund tell me th refund amount if amount is 10000 and dediction is 100",
    config=types.GenerateContentConfig(
        tools=[customer_support_tools],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="ANY"
            )
        )
    )
)

tool_responses = []

for call in response.function_calls or []:

    if call.name == "get_order_status":
        result = get_order_status(**call.args)

    elif call.name == "order_eligibility_status":
        result = order_eligibility_status(**call.args)

    elif call.name == "refund_calculation":
        result = refund_calculation(**call.args)

    else:
        print("Unknown function:", call.name)
        continue

    print("Tool result:", result)

    tool_response = types.Part.from_function_response(
        name=call.name,
        response={"result": result}
    )

    tool_responses.append(tool_response)


user_prompt = """
Check the status of order 1025, and tell me if it is
eligible for a refund. If eligible, calculate the
refund amount if amount is 10000 and deduction is 100.
"""

tool_response_content = types.Content(
    role="user",
    parts=tool_responses
)

final_response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_prompt)]
        ),
        response.candidates[0].content,
        tool_response_content
    ],
    config=types.GenerateContentConfig(
        tools=[customer_support_tools]
    )
)

print("\nFinal answer:")
print(final_response.text)
