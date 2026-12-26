
import os

from google import genai
from google.genai import types
from dotenv import load_dotenv

from classifier import classify_message

from rag import (
    create_knowledge_base,
    retrieve_policy,
    generate_answer
)

from tools import (
    get_order_status,
    order_eligibility_status,
    refund_calculation,
    get_order_status_declaration,
    check_return_declaration,
    refund_declaration
)


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API key is missing. Check your .env file."
    )


# --------------------------------------------------
# 2. INITIALIZE GEMINI CLIENT
# --------------------------------------------------

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 3. REGISTER CUSTOMER SUPPORT TOOLS
# --------------------------------------------------

customer_support_tool = types.Tool(
    function_declarations=[
        get_order_status_declaration,
        check_return_declaration,
        refund_declaration
    ]
)


# Registry of available Python functions
TOOL_REGISTRY = {
    "get_order_status": {
        "function": get_order_status,
        "required_args": {"order_id": int}
    },
    "order_eligibility_status": {
        "function": order_eligibility_status,
        "required_args": {"order_id": int}
    },
    "refund_calculation": {
        "function": refund_calculation,
        "required_args": {
            "amount": (int, float),
            "deduction": (int, float)
        }
    }
}


SYSTEM_INSTRUCTION = """
You are an AI customer support assistant.

You have access to the following tools:

1. get_order_status:
   Use this when the customer asks about a specific order's status.

2. order_eligibility_status:
   Use this when the customer asks whether a specific order
   is eligible for return.

3. refund_calculation:
   Use this to calculate a refund using an explicitly provided
   amount and deduction. This is a mock mathematical calculation only.

Rules:
- If the customer asks about general policies,
  do not call an order-related tool.
- If the customer asks about a specific order,
  select the appropriate tool.
- Never invent order IDs, amounts, or deductions.
- Do not assume a refund amount or deduction.
- If required information is missing, do not call the refund tool.
- Never claim that an actual refund has been processed;
  refund calculation is a mock mathematical operation only.
- Use actual Python tool results to generate a clear,
  customer-friendly response.
"""


# --------------------------------------------------
# 4. INITIALIZE KNOWLEDGE BASE
# --------------------------------------------------

collection = create_knowledge_base()


# --------------------------------------------------
# 5. HANDLE CUSTOMER SUPPORT TOOL REQUESTS
# --------------------------------------------------

def handle_order_status_request(client, message):

    # Ask Gemini to select the appropriate function
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[customer_support_tool]
        )
    )

    # Check whether Gemini selected a function
    function_calls = response.function_calls

    if not function_calls:
        return None

    # Get the selected function call
    function_call = function_calls[0]

    print("Selected tool:", function_call.name)
    print("Arguments:", function_call.args)

   
    args = dict(function_call.args)

    # Look up the selected function in the registry
    tool_config = TOOL_REGISTRY.get(function_call.name)

    if tool_config is None:
        raise ValueError(
            f"Unsupported tool: {function_call.name}"
        )

    # Validate the arguments
    required_args = tool_config["required_args"]

    if set(args.keys()) != set(required_args.keys()):
        raise ValueError("Invalid tool arguments")

    for arg_name, expected_type in required_args.items():

        value = args[arg_name]

        # Reject bool explicitly since bool is a subclass of int in Python
        if isinstance(value, bool) or not isinstance(value, expected_type):
            raise ValueError(f"Invalid argument: {arg_name}")

    # Execute the registered function
    selected_function = tool_config["function"]

    result = selected_function(**args)

    print("Tool result:", result)


    # Prepare the function response
    function_response_part = types.Part.from_function_response(
        name=function_call.name,
        response={
            "result": result
        }
    )

    # Preserve Gemini's original function-call response
    if not response.candidates:
        raise ValueError("Gemini did not return a valid candidate.")

    function_call_content = response.candidates[0].content

    # Send the function result back to Gemini
    final_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=message)
                ]
            ),
            function_call_content,
            types.Content(
                role="user",
                parts=[
                    function_response_part
                ]
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[customer_support_tool]
        )
    )

    return final_response.text


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main():

    message = input("Enter customer message: ")

    try:

        if not message.strip():
            print("Please enter an appropriate message.")
            return

        message = message.strip()

        # STEP 1: CLASSIFY CUSTOMER MESSAGE
        result = classify_message(
            client=client,
            message=message
        )

        print("\nCategory:", result.category)
        print("Reason:", result.reason)

        # STEP 2: HANDLE MESSAGE BASED ON CATEGORY

        if result.category == "URGENT":

            print("Action: Handle as a security incident.")

        elif result.category == "NORMAL":

            # First, check whether a tool is required
            answer = handle_order_status_request(
                client=client,
                message=message
            )

            if answer:

                print("\nAnswer:", answer)

            else:

                # If no tool is selected, use RAG
                policies = retrieve_policy(
                    collection,
                    message
                )

                answer = generate_answer(
                    client=client,
                    question=message,
                    policies=policies
                )

                print("\nAnswer:", answer)

        elif result.category == "LOW":

            print("Action: Send a simple response.")

        elif result.category == "SPAM":

            print("Action: Flag this message as spam.")

    except Exception as e:

        print("\nRequest failed:", e)


# --------------------------------------------------
# 7. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()
