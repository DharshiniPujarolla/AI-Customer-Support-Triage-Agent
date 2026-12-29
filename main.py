
from collections.abc import Mapping
import math
import os

from google import genai
from google.genai import types
from dotenv import load_dotenv
from logger_config import logger

from classifier import (
    REQUEST_TIMEOUT_MS,
    call_gemini_with_retry,
    classify_message,
    sanitize_error_message,
    validate_response_candidates,
)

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

# --------------------------------------------------
# 2. INITIALIZE GEMINI CLIENT
# --------------------------------------------------

client = (
    genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )
    if api_key
    else None
)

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



# --------------------------------------------------
# 5. HANDLE CUSTOMER SUPPORT TOOL REQUESTS
# --------------------------------------------------

def execute_registered_tool(tool_name, raw_args):
    """Validate tool name and arguments against TOOL_REGISTRY, then execute safely."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("Tool name must be a non-empty string.")

    tool_config = TOOL_REGISTRY.get(tool_name)
    if tool_config is None:
        raise ValueError(f"Unsupported tool: {tool_name}")

    if raw_args is None:
        args = {}
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    else:
        raise ValueError(f"Invalid arguments payload for tool '{tool_name}'.")

    required_args = tool_config["required_args"]

    missing_args = [arg_name for arg_name in required_args if arg_name not in args]
    if missing_args:
        raise ValueError(
            f"Missing required tool argument(s) for '{tool_name}': {', '.join(missing_args)}"
        )

    extra_args = [arg_name for arg_name in args if arg_name not in required_args]
    if extra_args:
        raise ValueError(
            f"Unexpected tool argument(s) for '{tool_name}': {', '.join(extra_args)}"
        )

    for arg_name, expected_type in required_args.items():
        value = args[arg_name]

        # Reject bool explicitly since bool is a subclass of int in Python
        if isinstance(value, bool) or not isinstance(value, expected_type):
            raise ValueError(f"Invalid argument: {arg_name}")

        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Invalid argument: {arg_name}")

    selected_function = tool_config.get("function")
    if not callable(selected_function):
        raise RuntimeError(f"Registered tool '{tool_name}' is not callable.")

    try:
        result = selected_function(**args)
    except Exception as exc:
        raise RuntimeError(
            f"Tool '{tool_name}' execution failed: {sanitize_error_message(exc)}"
        ) from exc

    if result is None:
        raise ValueError(f"Tool '{tool_name}' returned no result.")

    if isinstance(result, str) and not result.strip():
        raise ValueError(f"Tool '{tool_name}' returned an empty result.")

    if isinstance(result, (dict, list)) and len(result) == 0:
        raise ValueError(f"Tool '{tool_name}' returned an empty result.")

    if not isinstance(result, (str, int, float, dict, list, bool)):
        raise ValueError(f"Tool '{tool_name}' returned an unexpected result.")

    return result


def handle_order_status_request(client, message):
    if client is None:
        raise ValueError("Gemini client is not initialized.")

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Customer message cannot be empty.")

    # Ask Gemini to select the appropriate function
    response = call_gemini_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[customer_support_tool],
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            ),
        )
    )

    validate_response_candidates(response, "tool selection")

    # Check whether Gemini selected a function
    function_calls = getattr(response, "function_calls", None)

    if function_calls is None:
        return None

    if not isinstance(function_calls, (list, tuple)):
        raise ValueError("Gemini returned an invalid function_calls payload.")

    if len(function_calls) == 0:
        return None

    # Get the selected function call
    function_call = function_calls[0]
    if function_call is None:
        raise ValueError("Gemini returned an empty function call.")

    tool_name = getattr(function_call, "name", None)
    raw_args = getattr(function_call, "args", None)

    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("Gemini returned a function call without a valid tool name.")

    print("Selected tool:", tool_name)
    print("Arguments:", raw_args)

    result = execute_registered_tool(tool_name, raw_args)

    print("Tool result:", result)

    # Prepare the function response
    function_response_part = types.Part.from_function_response(
        name=tool_name,
        response={
            "result": result
        }
    )

    # Preserve Gemini's original function-call response
    candidates = getattr(response, "candidates", None)
    if candidates is None or (isinstance(candidates, (list, tuple)) and len(candidates) == 0):
        raise ValueError("Gemini did not return a valid candidate.")

    function_call_content = getattr(candidates[0], "content", None)
    if function_call_content is None:
        raise ValueError("Gemini returned a candidate without content.")

    # Send the function result back to Gemini
    final_response = call_gemini_with_retry(
        lambda: client.models.generate_content(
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
                tools=[customer_support_tool],
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            ),
        )
    )

    validate_response_candidates(final_response, "final response generation")

    final_text = getattr(final_response, "text", None)
    if not isinstance(final_text, str) or not final_text.strip():
        raise ValueError("Gemini returned an empty final response.")

    return final_text


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main():

    message = input("Enter customer message: ")

    try:
        logger.info("Customer support agent started.")
        collection = create_knowledge_base()

        if not message.strip():
            print("Please enter an appropriate message.")
            return

        message = message.strip()

        active_client = client
        if active_client is None:
            current_api_key = os.getenv("GEMINI_API_KEY")
            if not current_api_key:
                raise ValueError(
                    "Gemini API key is missing. Check your .env file."
                )
            active_client = genai.Client(
                api_key=current_api_key,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            )

        # STEP 1: CLASSIFY CUSTOMER MESSAGE
        result = classify_message(
            client=active_client,
            message=message
        )
        logger.info("Message classified as %s.", result.category)

        print("\nCategory:", result.category)
        print("Reason:", result.reason)

        # STEP 2: HANDLE MESSAGE BASED ON CATEGORY

        if result.category == "URGENT":

            print("Action: Handle as a security incident.")

        elif result.category == "NORMAL":
            logger.info("Processing normal customer request.")

            # First, check whether a tool is required
            answer = handle_order_status_request(
                client=active_client,
                message=message
            )

            if answer:

                print("\nAnswer:", answer)

            else:

                # If no tool is selected, use RAG
                logger.info("Routing request to RAG.")
                policies = retrieve_policy(collection, message)

                if not policies:
                    print("\nAnswer: I don't have enough relevant policy information to answer that question.")
                    return

                answer = call_gemini_with_retry(
                    lambda: generate_answer(
                        client=active_client,
                        question=message,
                        policies=policies
                    )
                )

                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Gemini returned an empty answer.")

                print("\nAnswer:", answer)

        elif result.category == "LOW":

            print("Action: Send a simple response.")

        elif result.category == "SPAM":

            print("Action: Flag this message as spam.")

    except Exception as e:
        logger.error("Customer request failed: %s", type(e).__name__)
        print("\nRequest failed:", sanitize_error_message(e))


# --------------------------------------------------
# 7. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    main()
