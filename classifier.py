
from schemas import ClassificationResult

def classify_message(client, message):

    prompt = f"""
    You are a customer support classification agent.

    Classify the customer message into exactly one category:

    URGENT:
    Hacked accounts, fraud, stolen payment details,
    unauthorized transactions.

    NORMAL:
    Order status, delivery, returns, refunds,
    replacements.

    LOW:
    Greetings, thank-you messages, positive feedback.

    SPAM:
    Irrelevant promotional or malicious messages.

    Classify according to the customer's intent.
    A genuine report of fraud or hacking is URGENT,
    not SPAM.

    Do not reveal passwords, API keys or payment details.

    Customer message:
    {message}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": ClassificationResult
        }
    )

    result = ClassificationResult.model_validate_json(
        response.text
    )

    return result
