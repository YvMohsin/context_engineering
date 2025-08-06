# 🧱 Context Engineering with LangGraph 

> ***“Context engineering is the art and science of filling the context window with just the right information at each step of an agent’s trajectory.”***

Agents rely on context—such as instructions, tool feedback, and external knowledge—to perform effectively. **Context engineering** ensures that at each step, an agent gets only what it needs. This repository provides interactive Jupyter notebooks demonstrating different strategies—**Write, Select, Compress, and Isolate**—all implemented with **LangGraph**.

<img width="1231" height="448" alt="Screenshot 2025-07-13 at 2 57 28 PM" src="https://github.com/user-attachments/assets/8e7b59e0-4bb0-48f6-aeba-2d789ada55e3" />

## 📁 Repository Overview

Explore the full set of notebooks in the `context_engineering/` directory—each showcasing a distinct context engineering strategy.

| #    | Notebook                     | Strategy         | Strategy Description                                         | Colab Link                                                   |
| ---- | ---------------------------- | ---------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 1    | **1_write_context.ipynb**    | Write Context    | Save context externally (e.g., memory, state) to reduce load on the context window. Ideal for persisting long-term or reusable information. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/1_write_context.ipynb) |
| 2    | **2_select_context.ipynb**   | Select Context   | Retrieve only the most relevant context into the LLM window. Supports tools like memory, RAG, and tool selection. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/2_select_context.ipynb) |
| 3    | **3_compress_context.ipynb** | Compress Context | Reduce token-heavy content via summarization. Useful for optimizing long conversations or tool outputs. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/3_compress_context.ipynb) |
| 4    | **4_isolate_context.ipynb**  | Isolate Context  | Separate workflows and data across agents or tasks. Prevents context overload via structured isolation. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/4_isolate_context.ipynb) |

## 🚀 Quickstart 

### Prerequisites
- Python 3.9 or higher
- [uv](https://docs.astral.sh/uv/) package manager
- [Deno](https://docs.deno.com/runtime/getting_started/installation/) required for the sandboxed environment in the `4_isolate_context.ipynb` notebook

### Installation
1. Clone the repository and activate a virtual environment:
```bash
git clone https://github.com/langchain-ai/context_engineering
cd context_engineering
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:
```bash
uv pip install -r requirements.txt
```

3. Set up environment variables for the model provider(s) you want to use:
```bash
export OPENAI_API_KEY="your-openai-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"
```

4. You can then run the notebooks in the `context_engineering` folder:

```
context_engineering/
├── 1_write_context.ipynb      # Examples of saving context externally
├── 2_select_context.ipynb     # Examples of retrieving relevant context
├── 3_compress_context.ipynb   # Examples of context compression techniques
└── 4_isolate_context.ipynb    # Examples of context isolation methods
```

## 📚 Background 

As Andrej Karpathy puts it, LLMs are like a [new kind of operating system](https://www.youtube.com/watch?si=-aKY-x57ILAmWTdw&t=620&v=LCEmiRjPEtQ&feature=youtu.be). The LLM is like the CPU and its [context window](https://docs.anthropic.com/en/docs/build-with-claude/context-windows) is like the RAM, serving as the model’s working memory. Just like RAM, the LLM context window has limited [capacity](https://lilianweng.github.io/posts/2023-06-23-agent/) to handle various sources of context. And just as an operating system curates what fits into a CPU’s RAM, we can think about “context engineering” playing a similar role. [Karpathy summarizes this well](https://x.com/karpathy/status/1937902205765607626):

> [Context engineering is the] ”…delicate art and science of filling the context window with just the right information for the next step.”

What are the types of context that we need to manage when building LLM applications? We can think of context engineering as an [umbrella](https://x.com/dexhorthy/status/1933283008863482067) that applies across a few different context types:

- **Instructions** – prompts, memories, few‑shot examples, tool descriptions, etc
- **Knowledge** – facts, memories, etc
- **Tools** – feedback from tool calls

Here’s a **cleaned-up and formatted** version of your **“Agent Challenges”** and **“Context Engineering Strategies”** sections, using emphasis, quote styling, and spacing to improve readability:

---

## ⚠️ Agent Challenges

Long-running tasks and accumulating feedback from tool calls often mean that agents consume **large numbers of tokens**. This presents several challenges:

* Exceeding the [context window limit](https://cognition.ai/blog/kevin-32b)
* Increased cost and latency
* Degraded performance

Drew Breunig [highlighted specific failure modes](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html) where excessive or poorly managed context reduces agent effectiveness.

> “Context engineering… is effectively the #1 job of engineers building AI agents.”
> — [Cognition](https://cognition.ai/blog/dont-build-multi-agents)

> *“Agents often engage in conversations spanning hundreds of turns, requiring careful context management strategies.”*
> — [Anthropic](https://www.anthropic.com/engineering/built-multi-agent-research-system)

---

## 🧭 Context Engineering Strategies

This repository explores four key strategies for managing agent context. These strategies are grounded in real-world use cases and implementations via LangGraph:

* **✍️ Write Context** – Save context **outside the LLM’s window** (e.g., in memory or persistent state).
* **🎯 Select Context** – **Retrieve only what’s needed** into the context window, based on relevance.
* **📦 Compress Context** – **Summarize or reduce** token-heavy data to fit within context limits.
* **🔒 Isolate Context** – **Separate tasks and workflows** to manage context more cleanly across agents or tools.

Each strategy is accompanied by practical examples in this repo—see the notebook table above or strategy sections below for detailed walkthroughs.

### 1. Write Context
**Description**: Saving information outside the context window to help an agent perform a task.

### 📚 **What's Covered in [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/1_write_context.ipynb)**

| Feature                      | Description                                                  |
  | ---------------------------- | ------------------------------------------------------------ |
  | **Scratchpads in LangGraph** | Using state objects to persist information during agent sessions. <br> • `StateGraph` implementation with `TypedDict` for structured data <br> • Writing context to state and accessing it across nodes <br> • Checkpointing for fault tolerance and pause/resume workflows |
  | **Memory Systems**           | Long-term persistence across multiple sessions. <br> • `InMemoryStore` for storing memories with namespaces <br> • Integration with checkpointing for comprehensive memory management <br> • Examples of storing and retrieving jokes with user context |

## 2. Select Context
**Description**: Pulling information into the context window to help an agent perform a task.

### 📚 **What's Covered in [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/2_select_context.ipynb)**
| Feature                  | Description                                                  |
| ------------------------ | ------------------------------------------------------------ |
| **Scratchpad Selection** | Fetching specific context from agent state. <br> • Selective state access in LangGraph nodes <br> • Multi-step workflows with context passing between nodes |
| **Memory Retrieval**     | Selecting relevant memories for current tasks. <br> • Namespace-based memory retrieval <br> • Context-aware memory selection to avoid irrelevant information |
| **Tool Selection**       | RAG-based tool retrieval for large tool sets. <br> • LangGraph Bigtool library for semantic tool search <br> • Embedding-based tool description matching <br> • Examples with math library functions and semantic retrieval |
| **Knowledge Retrieval**  | RAG implementation for external knowledge. <br> • Vector store creation with document splitting <br> • Retriever tools integrated with LangGraph agents <br> • Multi-turn conversations with context-aware retrieval |

## 3. Compress Context
**Description**: Retaining only the tokens required to perform a task.

### 📚 **What's Covered in [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/3_compress_context.ipynb)**
| Feature                        | Description                                                  |
| ------------------------------ | ------------------------------------------------------------ |
| **Conversation Summarization** | Managing long agent trajectories. <br> • End-to-end conversation summarization after task completion <br> • Token usage optimization (demonstrated reduction from 115k to 60k tokens) |
| **Tool Output Compression**    | Reducing token-heavy tool responses. <br> • Summarization of RAG retrieval results <br> • Integration with LangGraph tool nodes <br> • Practical examples with blog post retrieval and summarization |
| **State-based Compression**    | Using LangGraph state for context management. <br> • Custom state schemas with summary fields <br> • Conditional summarization based on context length |

## 4. Isolate Context
**Description**: Splitting up context to help an agent perform a task.

### 📚 **What's Covered in [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ashishpatel26/context_engineering/blob/main/context_engineering/4_isolate_context.ipynb)**
| Feature                    | Description                                                  |
| -------------------------- | ------------------------------------------------------------ |
| **Multi-Agent Systems**    | Separating concerns across specialized agents. <br> • Supervisor architecture for task delegation <br> • Specialized agents with isolated context windows (math expert, research expert) <br> • LangGraph Supervisor library implementation |
| **Sandboxed Environments** | Isolating context in execution environments. <br> • `PyodideSandboxTool` for secure code execution <br> • State isolation outside the LLM context window <br> • Examples of context storage in sandbox variables |
| **State-based Isolation**  | Using LangGraph state schemas for context separation. <br> • Structured state design for selective context exposure <br> • Field-based isolation within agent state objects |

---

**Thanks for reading :pray:**	

