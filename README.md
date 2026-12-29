# AI Customer Support Triage Agent

An AI-powered customer support agent built using Python and Google Gemini. It classifies customer messages, retrieves relevant company policies using Retrieval-Augmented Generation (RAG), and executes structured support actions through function calling.

The project focuses on building a reliable AI agent with input validation, controlled API retries, safe tool execution, error handling, logging, and automated testing.

## Features

### 1. AI Message Classification
- Classifies customer messages into URGENT, NORMAL, LOW, and SPAM categories.
- Uses Google Gemini for classification.
- Validates structured classification output using Pydantic.

### 2. Retrieval-Augmented Generation (RAG)
- Uses ChromaDB as a vector database for customer support policies.
- Retrieves relevant policy documents based on customer queries.
- Filters irrelevant results using a configurable relevance threshold.
- Handles empty retrieval results and unavailable policy information.
- Generates answers using retrieved policy context.

### 3. Gemini Function Calling
Supports structured Python tool execution for:
- Order status checks.
- Return eligibility checks.
- Mock refund calculations.

The agent validates tool names, required arguments, data types, and execution results before accepting tool outputs.

### 4. Reliability Engineering
- Configurable Gemini API request timeout.
- Bounded retries with exponential backoff for retryable failures.
- Handles network errors, timeouts, rate limits, and server errors.
- Validates missing or empty model responses.
- Handles invalid API responses and tool execution failures gracefully.

### 5. Logging and Monitoring
- Uses Python's logging module.
- Rotating log files to manage log size.
- Records classification results, API retries, request failures, and RAG routing.
- Avoids logging raw exception messages and sensitive credentials.

### 6. Automated Testing
- Unit tests for classification and response validation.
- Tests for retry behavior and error handling.
- Tests for tool argument validation and execution.
- Tests for RAG retrieval and answer generation.
- Uses mocks to test failure scenarios without relying on live API calls.

## Tech Stack

- Python
- Google Gemini API
- ChromaDB
- Pydantic
- python-dotenv
- httpx
- Python unittest framework
- Git and GitHub

## Project Structure

```text
AI-Customer-Support-Triage-Agent/
│
├── main.py
├── classifier.py
├── schemas.py
├── tools.py
├── rag.py
├── logger_config.py
│
├── test_agent_reliability.py
├── test_rag_reliability.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`agent.log` is generated at runtime and excluded from Git.

## How It Works

1. The customer enters a support message.
2. Gemini classifies the message into one of four categories.
3. Pydantic validates the classification response.
4. Python routes the request based on its category.

### Request Routing

- **URGENT:** Flags security-related or urgent incidents for appropriate handling.
- **LOW:** Handles low-priority messages.
- **SPAM:** Identifies promotional or irrelevant messages.
- **NORMAL:** Proceeds to structured tool calling or policy retrieval.

### Tool Execution Flow

For order-related requests:

1. Gemini selects the appropriate function and provides its arguments.
2. Python validates the selected tool and its arguments.
3. The registered Python function executes.
4. The result is sent back to Gemini.
5. Gemini generates a customer-friendly response.

### RAG Flow

For general policy questions where no order-related tool is selected:

1. Python routes the request to the RAG pipeline.
2. ChromaDB retrieves relevant policy documents.
3. A relevance threshold filters unrelated results.
4. If relevant policies are found, Gemini generates an answer using the retrieved context.
5. If no relevant policies are found, the agent returns a safe fallback response.

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/DharshiniPujarolla/AI-Customer-Support-Triage-Agent.git
cd AI-Customer-Support-Triage-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure your API key

Create a `.env` file in the project directory:

```text
GEMINI_API_KEY=your_api_key_here
```

Get your API key from Google AI Studio.

**Important:** Never commit your `.env` file or expose your API key.

### 5. Run the project

```bash
python main.py
```

## Running Tests

Run the complete automated test suite:

```bash
python -m unittest discover -v
```

The current test suite contains **29 automated tests** covering classification, retries,