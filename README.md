# benchmarking-ai-agents
CAST - Benchmarking and Optimizing AI Agent Configurations for Software Analysis

# LLM Observability
For LLM observability, we will use LangSmith. In order to use Langsmith properly, you will only have to:
- Create an account: Sign up at smith.langchain.com
- Create an API key: Go to your Settings page → API Keys → Create API Key. Copy the key and put it in the LANGSMITH_API_KEY field of your .env file.

Visit LangSmith documentation if you have any questions: https://docs.langchain.com/langsmith/home

# Dependencies Configuration

Here it is defined how to manage dependencies, we are going to use poetry in this project. Please refere to the doc of poetry https://python-poetry.org/docs/basic-usage/.
Initial usage:

  - First clone this repository: git clone <REPO>
  - Go inside the repository's folder
  - Install poetry (one way): curl -sSL https://install.python-poetry.org | python3 -
  - Create a virtual environment the usual way: python -m venv /path/to/new/virtual/environment
  - Execute: poetry shell (this will make you enter the venv)
  - Execute: poetry install (to install all dependencies so far)
  - When wanting to add dependencies (like new libraries), execute: poetry add
  - Every time that you clone a repo and there are new dependencies installed by others, execute: poetry install.

NOTE: **Do not install torch using poetry**, this is because we are going to work using CUDA machines, this machines need specific versions of torch and we are going to install them independently in each machines to match its requirements. How to properly install torch: https://pytorch.org/get-started/locally/
