# AI Customer Support Triage Agent

An AI-powered customer support agent built using Python, Google Gemini, ChromaDB, and Pydantic. It classifies customer messages, retrieves relevant company policies using Retrieval-Augmented Generation (RAG), and routes requests to appropriate support actions.

## Features

- **AI Message Classification:** Classifies customer messages into URGENT, NORMAL, LOW, and SPAM categories using Google Gemini.
- **Structured Output Validation:** Uses Pydantic to validate AI classification results.
- **Retrieval-Augmented Generation (RAG):** Uses ChromaDB to retrieve relevant customer support policies and generate context-based answers.
- **Tool Calling:** Supports order status checks, return eligibility checks, and refund calculations using Python functions.
- **Input Validation:** Handles empty messages and invalid inputs.
- **Error Handling:** Handles API and validation errors.
- **Order ID Extraction:** Uses Python regular expressions to identify order IDs accurately.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Google Gemini API | AI message classification and response generation |
| ChromaDB | Vector database for policy retrieval |
| Pydantic | Structured output validation |
| python-dotenv | Environment variable management |

## Project Structure

```text
AI-Customer-Support-Triage-Agent/
│
├── main.py
├── classifier.py
├── schemas.py
├── tools.py
├── rag.py
├── test_rag.py
├── tools_test.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## How It Works

1. The user enters a customer support message.
2. Google Gemini classifies the message into one of four categories.
3. Pydantic validates the classification output.
4. The agent routes the message based on its category:

   - **URGENT:** Handles security-related incidents such as hacked accounts and unauthorized transactions.
   - **NORMAL:** Uses RAG or Python tools to answer customer queries.
   - **LOW:** Handles greetings and positive feedback.
   - **SPAM:** Flags promotional or irrelevant messages.

5. The agent displays the relevant response or action.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DharshiniPujarolla/AI-Customer-Support-Triage-Agent.git

cd AI-Customer-Support-Triage-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project directory.

Copy the contents of `.env.example` and replace the placeholder with your Google Gemini API key.

```env
GEMINI_API_KEY=your_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never upload your actual `.env` file or API key to GitHub.

### 5. Run the application

```bash
python main.py
```

## Example

**Input:**

```text
My account has been hacked. Someone made an unauthorized transaction.
```

**Output:**

```text
Category: URGENT

Reason: The customer is reporting a hacked account
and unauthorized transactions.

Action: Handle as a security incident.
```

## Testing

The application has been tested with the following scenarios:

- Thank-you and positive feedback messages.
- Promotional and spam messages.
- Unknown order IDs.
- Empty and whitespace-only inputs.
- Customer policy questions.
- Refund processing time queries.
- Order status and return eligibility queries.

## Future Improvements

- Develop a web-based user interface.
- Integrate a real order management database.
- Implement customer authentication and authorization.
- Add human approval before executing actual refunds.
- Improve automated testing, logging, and monitoring.

## Important Note

This project is an educational prototype.

- Order information is based on mock data.
- Refund calculations are simulated and do not execute real transactions.
- The application does not access a live customer database.

## Author

**Dharshini Pujarolla**

[GitHub Profile](https://github.com/DharshiniPujarolla)

---

Built as a hands-on project to explore AI agents, LLM integration, RAG, structured outputs, and tool calling.
