# AI Customer Support Triage Agent

An AI-powered customer support agent built using Python and Google Gemini. It classifies customer messages, retrieves relevant company policies using RAG, and routes requests to appropriate support actions.

## Features

- **AI Message Classification:** Classifies messages into URGENT, NORMAL, LOW and SPAM categories.
- **Structured Output Validation:** Uses Pydantic to validate classification results.
- **Retrieval-Augmented Generation (RAG):** Uses ChromaDB to retrieve relevant customer support policies.
- **Tool Calling:** Supports order status checks, return eligibility checks and refund calculations.
- **Input Validation:** Handles empty messages and invalid inputs.
- **Error Handling:** Handles API and validation errors.
- **Order ID Extraction:** Uses Python regular expressions to identify order IDs.

## Tech Stack

- Python
- Google Gemini API
- ChromaDB
- Pydantic
- python-dotenv

## Project Structure

```text
AI-Customer-Support-Triage-Agent/
│
├── main.py
├── classifier.py
├── schemas.py
├── tools.py
├── rag.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## How It Works

1. The user enters a customer support message.
2. Gemini classifies the message into one of four categories.
3. Pydantic validates the classification output.
4. The agent routes the message:
   - URGENT: Handles security-related incidents.
   - NORMAL: Uses RAG or Python tools to answer customer queries.
   - LOW: Provides a simple response.
   - SPAM: Flags promotional or irrelevant messages.
5. The agent displays the relevant response or action.

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Customer-Support-Triage-Agent.git
cd AI-Customer-Support-Triage-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Create a `.env` file in the project directory:

```text
GEMINI_API_KEY=your_api_key_here
```

Get your API key from Google AI Studio.

### 5. Run the project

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
Action: Handle as a security incident.
```

## Testing

The project was tested with:

- Thank-you messages.
- Promotional spam messages.
- Unknown order IDs.
- Empty and whitespace-only inputs.
- Customer policy questions.
- Refund processing time queries.
- Order status and return eligibility queries.

## Future Improvements

- Add a web-based user interface.
- Connect to a real order management database.
- Implement authenticated customer access.
- Add human approval before executing refunds.
- Improve automated testing and logging.

## Important Note

This is an educational prototype. Order information and refund calculations use mock data. It does not execute real refunds or access a live customer database.

## Author

Built as a hands-on AI agent development project.
