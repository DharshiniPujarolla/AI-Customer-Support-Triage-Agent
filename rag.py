
import chromadb


# Experimental threshold for the current policy dataset.
RELEVANCE_THRESHOLD = 1.5


def create_knowledge_base():

    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="customer_support"
    )

    documents = [
        "Customers can return products within 30 days of purchase.",
        "Refunds are processed within 5 to 7 business days.",
        "Products must be unused and in their original packaging.",
        "Damaged products can be returned even after 30 days.",
        "Customers can track orders using their order ID."
    ]

    # Avoid adding duplicate documents during repeated initialization.
    existing_ids = collection.get()["ids"]

    new_documents = [
        (doc_id, document)
        for doc_id, document in zip(
            ["policy1", "policy2", "policy3", "policy4", "policy5"],
            documents
        )
        if doc_id not in existing_ids
    ]

    if new_documents:
        collection.add(
            documents=[item[1] for item in new_documents],
            ids=[item[0] for item in new_documents]
        )

    return collection


def retrieve_policy(collection, question):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    results = collection.query(
        query_texts=[question],
        n_results=2,
        include=["documents", "distances"]
    )

    documents = results.get("documents")
    distances = results.get("distances")

    if not documents or not documents[0]:
        return []

    if not distances or not distances[0]:
        return []

    if len(documents[0]) != len(distances[0]):
        raise ValueError("Invalid retrieval results.")

    relevant_policies = []

    for document, distance in zip(documents[0], distances[0]):

        if not isinstance(document, str) or not document.strip():
            continue

        if distance is None:
            continue

        if distance <= RELEVANCE_THRESHOLD:
            relevant_policies.append(document)

    return relevant_policies


def generate_answer(client, question, policies):

    if not policies:
        raise ValueError("No relevant policies available.")

    context = "\n".join(policies)

    prompt = f"""
    You are a customer support assistant.

    Answer the customer's question using ONLY
    the company policies provided below.

    If the answer is not available in the policies,
    say that you do not have enough information.

    Company policies:
    {context}

    Customer question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = getattr(response, "text", None)

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Gemini returned an empty RAG response.")

    return answer
