import chromadb

def create_knowledge_base():

    client = chromadb.Client()

    collection = client.create_collection(
        name = "customer_support"
    )


    documents = [
            "Customers can return products within 30 days of purchase.",
            "Refunds are processed within 5 to 7 business days.",
            "Products must be unused and in their original packaging.",
            "Damaged products can be returned even after 30 days.",
            "Customers can track orders using their order ID."
    ]

    collection.add(
            documents=documents,
            ids=["policy1", "policy2", "policy3", "policy4", "policy5"]
    )

    return collection


def retrieve_policy(collection, question):

    results = collection.query(
        query_texts=[question],
        n_results=2
    )

    return results["documents"][0]

def generate_answer(client, question, policies):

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

    return response.text