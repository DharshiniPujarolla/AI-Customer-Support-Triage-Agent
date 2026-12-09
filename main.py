import os
from google import genai
from dotenv import load_dotenv
from classifier import classify_message
from tools import (get_order_status, order_eligibility_status, refund_calculation)
from rag import (create_knowledge_base, retrieve_policy, generate_answer)
import re


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key is missing. Check your .env file.")

client = genai.Client(api_key=api_key)
collection = create_knowledge_base()

message = input("Enter customer message: ")

try:
    if not message.strip():
        print("Please enter an appropriate message.")

    else:
        message = message.strip()

        result = classify_message(
            client=client,
            message=message
        )

        print("Category:", result.category)
        print("Reason:", result.reason)

        if result.category == "URGENT":
            print("Action: Handle as a security incident.")  

        elif result.category == "NORMAL":
            match = re.search(
                r"\border(?:\s+id)?\s*#?\s*(\d+)\b",
                message,
                re.IGNORECASE
            )

            has_order_id = match is not None

            if has_order_id:

                if has_order_id:
                    order_id = int(match.group(1))

                # Check order status if requested
                if "status" in message or "processing" in message or "delayed" in message:
                    status = get_order_status(order_id=order_id)
                    print("Status:", status)

                # Check return eligibility if requested
                if "return" in message or "refund" in message or "eligible" in message:
                    eligibility = order_eligibility_status(order_id=order_id)
                    print("Eligibility:", eligibility)

                    # Calculate refund only after eligibility is confirmed
                    if eligibility.startswith("Eligible"):
                        refund = refund_calculation(
                            amount=10000,
                            deduction=100
                        )
                        print("Refund amount:", refund)

            else:
                policies = retrieve_policy(collection, message)

                answer = generate_answer(
                    client=client,
                    question=message,
                    policies=policies
                )

                print("Answer:", answer)
        elif result.category == "LOW":
            print("Action: Send a simple response.")

        elif result.category == "SPAM":
            print("Action: Flag this message as spam.")

except Exception as e:
    print("Classification failed:", e)
