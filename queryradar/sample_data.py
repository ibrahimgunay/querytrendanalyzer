"""Sample eval data — realistic AI-assistant queries with known planted drift.

Generates two CSV files (baseline.csv, current.csv) that demonstrate every
drift pattern the pipeline detects:

  NEW       ai_safety cluster   — 0 queries in baseline, 25 in current
  GROWING   coding queries      — 20 baseline → 28 current (+40%)
  SHRINKING product questions   — 18 baseline → 12 current (-33%)
  DEGRADED  data_science        — same query volume, but bad responses in current
  STABLE    writing, concepts   — unchanged

Run this file directly to (re)generate the CSVs:
  python -m queryradar.sample_data
"""
from __future__ import annotations

import csv
import os

# ──────────────────────────────────────────── realistic query pools
_QUERIES: dict[str, list[tuple[str, str]]] = {
    # (query_text, good_response)

    "coding": [
        ("How do I use async/await in Python?",
         "Use `async def` for coroutines and `await` to pause execution. "
         "Run with `asyncio.run(main())`."),
        ("Debug this JavaScript: `const x = null; x.toString()`",
         "This throws a TypeError because you're calling a method on null. "
         "Guard with `x?.toString()` or check `if (x !== null)`."),
        ("What's the difference between `==` and `===` in JavaScript?",
         "`==` does type coercion (1 == '1' is true); `===` checks type and value "
         "(1 === '1' is false). Always prefer `===`."),
        ("How do I reverse a string in Python?",
         "Use slicing: `s[::-1]`. Or `''.join(reversed(s))`."),
        ("Explain Python's GIL",
         "The Global Interpreter Lock prevents multiple threads from executing "
         "Python bytecode simultaneously. Use multiprocessing or async for parallelism."),
        ("How do I flatten a nested list in Python?",
         "Use `[item for sublist in nested for item in sublist]` or "
         "`itertools.chain.from_iterable(nested)`."),
        ("What is a closure in JavaScript?",
         "A function that retains access to its outer scope even after the outer "
         "function returns. Useful for data encapsulation and factory functions."),
        ("How do I read a JSON file in Python?",
         "Use `import json; with open('f.json') as f: data = json.load(f)`."),
        ("Difference between list and tuple in Python?",
         "Lists are mutable (can change after creation); tuples are immutable. "
         "Use tuples for fixed data, lists when you need to append/remove."),
        ("How do I sort a dict by value in Python?",
         "Use `sorted(d.items(), key=lambda x: x[1])` or "
         "`dict(sorted(d.items(), key=lambda x: x[1]))`."),
        ("What is a Python decorator?",
         "A function that wraps another function to extend its behaviour without "
         "modifying it. Use `@functools.wraps` to preserve the wrapped function's metadata."),
        ("How do I make an HTTP request in Python?",
         "Use the `requests` library: `import requests; r = requests.get(url); "
         "print(r.json())`."),
        ("What's the difference between `is` and `==` in Python?",
         "`is` checks object identity (same memory address); `==` checks value equality. "
         "Never use `is` for comparing values."),
        ("How do I handle exceptions in Python?",
         "Use `try/except/finally`. Catch specific exceptions: `except ValueError as e:`. "
         "Use `finally` for cleanup code."),
        ("What is React's useEffect hook?",
         "Runs side effects after renders. Pass a dependency array to control when it runs. "
         "Return a cleanup function to avoid memory leaks."),
        ("How do I create a virtual environment in Python?",
         "Run `python -m venv .venv` then `source .venv/bin/activate` (Unix) or "
         "`.venv\\Scripts\\activate` (Windows)."),
        ("Explain list comprehensions in Python",
         "`[expr for item in iterable if condition]`. Faster and more readable "
         "than equivalent for-loops for simple transformations."),
        ("How do I merge two dictionaries in Python?",
         "Python 3.9+: `merged = d1 | d2`. Earlier: `merged = {**d1, **d2}`."),
        ("What is a REST API?",
         "An architectural style using HTTP methods (GET/POST/PUT/DELETE) and "
         "stateless requests to expose resources at URL endpoints as JSON/XML."),
        ("How do I connect to a database in Python?",
         "Use `sqlite3` for local DBs or `psycopg2`/`sqlalchemy` for Postgres. "
         "Always use parameterised queries to prevent SQL injection."),
        # extra queries for current window (growing cluster)
        ("How do I use Python dataclasses?",
         "Decorate a class with `@dataclass`. Fields are declared as class variables "
         "with type hints. Auto-generates `__init__`, `__repr__`, `__eq__`."),
        ("What is the difference between deep copy and shallow copy?",
         "Shallow copy (`copy.copy`) copies the object but shares nested objects. "
         "Deep copy (`copy.deepcopy`) recursively copies everything."),
        ("How do I use f-strings in Python?",
         "`f'Hello {name}'` — evaluated at runtime. Supports expressions: "
         "`f'{2+2}'`. Use `!r` for repr, `!s` for str."),
        ("What is a Python generator?",
         "A function using `yield` instead of `return`. Returns an iterator "
         "without building the whole sequence in memory. Use for large datasets."),
        ("How do I implement binary search in Python?",
         "Use `bisect.bisect_left(sorted_list, target)` from the standard library, "
         "or implement: mid = (lo+hi)//2 in a while loop."),
        ("Explain Python's context managers",
         "Implement `__enter__` and `__exit__` (or use `contextlib.contextmanager`). "
         "The `with` statement guarantees cleanup even if exceptions occur."),
        ("How do I profile Python code?",
         "Use `cProfile` for function-level profiling: `python -m cProfile script.py`. "
         "For line-level: `line_profiler`. For memory: `memory_profiler`."),
        ("What is memoization?",
         "Caching function results for repeated inputs. Use `functools.lru_cache` or "
         "`functools.cache`. Trades memory for speed."),
    ],

    "data_science": [
        ("How do I calculate the mean of a column in pandas?",
         "Use `df['col'].mean()`. For grouped means: `df.groupby('g')['col'].mean()`."),
        ("What is overfitting in machine learning?",
         "When a model learns training data too well, including noise, and performs "
         "poorly on unseen data. Fix with regularization, more data, or simpler models."),
        ("How do I split data for training and testing?",
         "Use `sklearn.model_selection.train_test_split(X, y, test_size=0.2, "
         "random_state=42)`."),
        ("Explain gradient descent",
         "Iteratively moves parameters in the direction that reduces the loss function "
         "by computing the gradient and stepping by learning_rate × gradient."),
        ("What is a confusion matrix?",
         "A 2×2 table showing TP, TN, FP, FN. Precision = TP/(TP+FP), "
         "Recall = TP/(TP+FN), F1 = harmonic mean of precision and recall."),
        ("How do I handle missing values in pandas?",
         "Check with `df.isnull().sum()`. Drop with `df.dropna()`. Fill with "
         "`df.fillna(value)` or `df.fillna(df.mean())`."),
        ("What is the difference between bagging and boosting?",
         "Bagging trains models in parallel on random subsets (e.g. Random Forest). "
         "Boosting trains sequentially, each model correcting the previous (e.g. XGBoost)."),
        ("How do I normalise features for ML?",
         "Use `sklearn.preprocessing.StandardScaler` for zero mean/unit variance, "
         "or `MinMaxScaler` for [0,1] range. Fit on training data only."),
        ("Explain the bias-variance tradeoff",
         "High bias = underfitting (too simple). High variance = overfitting (too complex). "
         "Goal is the sweet spot with low bias and low variance."),
        ("What is cross-validation?",
         "Splits data into k folds, trains on k-1 and tests on 1, rotating the test fold. "
         "Gives a more reliable performance estimate than a single train/test split."),
        ("How do I create a scatter plot in matplotlib?",
         "Use `plt.scatter(x, y, c=color, s=size, alpha=0.6)`. Add "
         "`plt.xlabel/ylabel/title` and `plt.show()`."),
        ("What is SMOTE?",
         "Synthetic Minority Oversampling Technique. Creates synthetic samples for "
         "imbalanced classes by interpolating between existing minority samples."),
        ("How do I use groupby in pandas?",
         "`df.groupby('category').agg({'sales': 'sum', 'qty': 'mean'})`. "
         "Chain `.reset_index()` to flatten the result."),
        ("What is a p-value?",
         "The probability of observing data as extreme as yours if the null hypothesis "
         "is true. p < 0.05 is conventionally significant, but interpret in context."),
        ("How do I implement k-means clustering?",
         "Use `sklearn.cluster.KMeans(n_clusters=k, random_state=42).fit(X)`. "
         "Choose k with the elbow method or silhouette score."),
        ("What is regularization in machine learning?",
         "Adds a penalty for complexity to the loss function. L1 (Lasso) promotes "
         "sparsity; L2 (Ridge) shrinks coefficients. Controls overfitting."),
        ("How do I detect outliers in a dataset?",
         "Use IQR method: values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. "
         "Or Z-score: |z| > 3. For high-dimensional data: Isolation Forest."),
        ("Explain attention mechanism in transformers",
         "Computes query-key dot products, scales by √d_k, applies softmax to get "
         "attention weights, then multiplies by values. Allows each token to attend "
         "to all others."),
        ("How do I tune hyperparameters?",
         "Use `sklearn.model_selection.GridSearchCV` for exhaustive search or "
         "`RandomizedSearchCV` for large spaces. Or use Optuna/Hyperopt for Bayesian "
         "optimization."),
        ("What is feature importance in Random Forest?",
         "Measured by average decrease in impurity (Gini) when a feature is used for "
         "splitting. Access via `model.feature_importances_`."),
    ],

    "writing": [
        ("Help me write a professional email declining a meeting",
         "Subject: Re: [Meeting topic]\n\nThank you for the invitation. Unfortunately "
         "I won't be able to attend due to a prior commitment. Could we reschedule, "
         "or would a brief async update work instead?"),
        ("Summarize this in one sentence: [long paragraph about climate change]",
         "Global temperatures are rising due to human activity, causing severe weather "
         "events, sea-level rise, and ecosystem disruption that requires immediate action."),
        ("How do I write a good pull request description?",
         "Include: what the PR does (1-2 sentences), why (motivation/ticket link), "
         "how to test it, and any breaking changes or caveats."),
        ("Help me improve this sentence: 'The meeting was not unproductive'",
         "Prefer the positive: 'The meeting was productive.' Avoid double negatives."),
        ("What's the difference between 'affect' and 'effect'?",
         "'Affect' is usually a verb (to influence). 'Effect' is usually a noun (the result). "
         "Memory aid: RAVEN — Remember Affect Verb Effect Noun."),
        ("How do I write an executive summary?",
         "State the purpose, key findings, recommendations, and next steps — all in "
         "one page. Write it last, after the full document. Assume the reader won't "
         "read further."),
        ("Help me write a Slack message asking for a deadline extension",
         "Hey [name] — I wanted to flag that [task] is taking longer than expected "
         "due to [reason]. Could we extend the deadline to [new date]? Happy to discuss."),
        ("What makes a good technical document?",
         "Clear audience definition, consistent terminology, step-by-step structure "
         "with examples, version history, and a troubleshooting section. Prefer active voice."),
        ("How do I format a bullet list professionally?",
         "Start each bullet with the same grammatical structure (parallel form). "
         "Use bullets for 3+ items. Keep each bullet to 1-2 lines. No period if incomplete sentences."),
        ("Help me write a bio for a conference speaker page",
         "[Name] is a [role] at [company] working on [area]. Previously, [1-2 prior roles]. "
         "[He/She/They] speak[s] on [topic] and can be found at [handle/link]."),
        ("How do I write a good error message for users?",
         "Say what happened, why it happened (briefly), and what the user can do next. "
         "Never blame the user. Avoid jargon. Include an error code for support."),
        ("What is the inverted pyramid structure in writing?",
         "Put the most important information first (the lede), then supporting details, "
         "then background. Readers who stop early still get the key point."),
        ("Help me write a polite follow-up email",
         "Subject: Following up on [topic]\n\nHi [name], I wanted to follow up on my "
         "message from [date] about [topic]. Let me know if you need any more info. "
         "Happy to set up a call if that's easier."),
        ("How do I write clear API documentation?",
         "Each endpoint needs: description, method+URL, request parameters with types "
         "and whether required, response schema with example, error codes, and a code sample."),
        ("Improve this subject line: 'Update on the thing we discussed'",
         "Be specific: 'Q3 roadmap update — decision needed by Friday' or "
         "'Follow-up: API migration timeline'. Good subject lines state the action required."),
        ("What is plain language writing?",
         "Writing that the intended audience can understand on first reading. "
         "Short sentences, active voice, common words, and clear structure. "
         "Used in legal, government, and technical writing for accessibility."),
        ("Help me write a README introduction",
         "Start with what the project does in one sentence, who it's for, and why it's "
         "better/different. Then: quick install, minimal example, and link to full docs."),
        ("How do I give constructive feedback in writing?",
         "Use SBI: Situation (when/where), Behaviour (what they did), Impact (effect). "
         "Be specific, focus on the work not the person, and suggest a concrete improvement."),
        ("What's the Oxford comma and should I use it?",
         "A comma before 'and' in a list of 3+: 'apples, bananas, and oranges'. "
         "Use it — it prevents ambiguity ('I dedicate this to my parents, God and Ayn Rand')."),
        ("How do I write a good LinkedIn post?",
         "Hook in the first line (before 'see more'), tell a specific story or insight, "
         "keep it to 150-300 words, end with a question or call to action. No hashtag spam."),
    ],

    "products": [
        ("Compare GPT-4o and Claude Sonnet for coding tasks",
         "Both excel at code generation. GPT-4o has stronger tool use in the API; "
         "Claude Sonnet handles very long context windows better. Test both on your "
         "specific use case."),
        ("What's the best laptop for machine learning?",
         "Apple MacBook Pro M3/M4 Max for local inference and great battery. "
         "For GPU training: a workstation with RTX 4090 or cloud compute. "
         "Budget pick: Framework with 32GB RAM."),
        ("Is Notion or Obsidian better for knowledge management?",
         "Notion is better for teams and databases; Obsidian is better for personal "
         "knowledge graphs and offline-first markdown. Choose based on collaboration needs."),
        ("What are the best free alternatives to GitHub Copilot?",
         "Codeium (free tier, VSCode + JetBrains), Supermaven (fast, free tier), "
         "or self-host Ollama with CodeLlama/StarCoder."),
        ("Should I use PyTorch or TensorFlow in 2025?",
         "PyTorch dominates research and is catching up in production. TensorFlow/Keras "
         "is strong for mobile (TFLite) and existing production deployments. "
         "New projects: default to PyTorch."),
        ("What's the best vector database for a small startup?",
         "Chroma (easiest to start, local), Qdrant (production-ready, fast), "
         "Pinecone (managed, serverless). Start with Chroma, migrate to Qdrant when you scale."),
        ("Review Cursor as a coding assistant",
         "Cursor is among the best AI IDEs — VSCode-compatible, strong Claude/GPT "
         "integration, good multi-file context. Main downside: subscription cost "
         "and vendor lock-in risk."),
        ("Is Vercel or AWS better for deploying a Next.js app?",
         "Vercel is purpose-built for Next.js — zero-config, great DX, instant previews. "
         "AWS is cheaper at scale and more flexible. Start on Vercel, consider migrating "
         "at significant traffic."),
        ("What's the difference between Kafka and RabbitMQ?",
         "Kafka is a distributed log — high throughput, retention, replay. "
         "RabbitMQ is a message broker — routing, acknowledgments, lower throughput. "
         "Kafka for event streaming; RabbitMQ for task queues."),
        ("Which cloud provider is best for ML workloads?",
         "AWS has the widest ML service range (SageMaker). GCP is strong for TPUs and "
         "Vertex AI. Azure integrates well with Microsoft stack. All have similar GPU pricing."),
        ("Is Jira or Linear better for a software team?",
         "Linear is faster, cleaner, and loved by small engineering teams. "
         "Jira is more configurable and integrates better in enterprise environments. "
         "Under 50 engineers: Linear."),
        ("Best monitoring tool for a Python microservice?",
         "Prometheus + Grafana for self-hosted. Datadog for managed with traces. "
         "New Relic for APM + logs. If on AWS: CloudWatch is fine to start."),
        ("Should I use Redis or Memcached for caching?",
         "Redis: richer data types, persistence, pub/sub, cluster mode. "
         "Memcached: simpler, slightly faster for pure key-value at scale. "
         "Default to Redis — it does everything Memcached does and more."),
        ("What's the best ORM for Python?",
         "SQLAlchemy (most powerful, both Core and ORM modes). Django ORM (best within "
         "Django). Tortoise ORM (async). Pydantic + SQLModel for FastAPI projects."),
        ("Compare Tailwind CSS vs plain CSS",
         "Tailwind: faster iteration, consistent design, no naming decisions, large "
         "bundle if not purged. Plain CSS: full control, steeper learning curve for "
         "consistency. Tailwind wins for most product work."),
        ("Is FastAPI or Django better for a new backend?",
         "FastAPI: modern, async, great for APIs, automatic OpenAPI docs, fast. "
         "Django: batteries-included, admin panel, ORM, better for content-heavy apps. "
         "API-only service: FastAPI. Full web app: Django."),
        ("Best tool for managing Python dependencies?",
         "Poetry (best DX, lock files, publishing). pip + requirements.txt (simple). "
         "PDM (PEP 582). Avoid conda for pure Python — it's slower and more complex."),
        ("What headphones are best for remote work?",
         "Sony WH-1000XM5 or Bose QC45 for ANC. Apple AirPods Max for Apple ecosystem. "
         "Budget: Anker Q45. For calls specifically: Jabra Evolve2 55."),
    ],

    "concepts": [
        ("What is a transformer model?",
         "A neural network architecture using self-attention to process sequences. "
         "Introduced in 'Attention Is All You Need' (2017). Foundation of GPT, BERT, "
         "T5, and most modern LLMs."),
        ("Explain the CAP theorem",
         "A distributed system can only guarantee two of: Consistency, Availability, "
         "Partition tolerance. In practice, partition tolerance is required, so you "
         "choose CP (e.g. HBase) or AP (e.g. Cassandra)."),
        ("What is retrieval-augmented generation (RAG)?",
         "Combines a retrieval system (vector search over documents) with a language "
         "model. The retrieved documents are added to the prompt context, grounding "
         "the model's answer in specific knowledge."),
        ("Explain zero-shot vs few-shot learning",
         "Zero-shot: the model answers without any examples. Few-shot: you provide "
         "2-5 examples in the prompt. Few-shot generally improves accuracy for "
         "complex or domain-specific tasks."),
        ("What is the difference between supervised and unsupervised learning?",
         "Supervised: trains on labelled data (input → output pairs). "
         "Unsupervised: finds patterns in unlabelled data (clustering, dimensionality "
         "reduction). Semi-supervised uses a small labelled set with large unlabelled."),
        ("What is a vector embedding?",
         "A dense numerical representation of data (text, image, etc.) in a "
         "high-dimensional space where similar items are close together. Used in "
         "semantic search, recommendation, and RAG."),
        ("What is RLHF?",
         "Reinforcement Learning from Human Feedback. Trains a reward model on human "
         "preference data, then fine-tunes the LLM with RL to maximise that reward. "
         "Used to align models with human values."),
        ("Explain microservices vs monolith",
         "Monolith: single deployable unit, simple to develop and debug but hard to "
         "scale independently. Microservices: small independent services communicating "
         "via APIs — easier to scale/deploy but complex to operate."),
        ("What is fine-tuning an LLM?",
         "Continuing training on task-specific data to adapt a pre-trained model. "
         "Full fine-tuning updates all weights; LoRA/QLoRA updates only low-rank "
         "adapter matrices — much cheaper."),
        ("What is CI/CD?",
         "Continuous Integration (auto-build and test on every commit) and Continuous "
         "Delivery/Deployment (auto-deploy passing builds). Reduces manual steps, "
         "speeds feedback loops, catches regressions early."),
        ("What is A/B testing?",
         "Randomly assign users to control (A) and treatment (B) groups and measure "
         "a metric. Statistical test determines if the difference is significant. "
         "Used for product experiments."),
        ("What is a large language model?",
         "A neural network trained on large text corpora to predict the next token. "
         "Emergent capabilities appear at scale. Examples: GPT-4, Claude, Llama 3, Gemini."),
        ("What is observability in software?",
         "The ability to understand a system's internal state from its outputs. "
         "Three pillars: logs (events), metrics (numbers over time), traces (request paths). "
         "Enables debugging production without code changes."),
        ("Explain chain-of-thought prompting",
         "Adding 'think step by step' or example reasoning chains to prompts. "
         "Significantly improves performance on multi-step reasoning tasks. "
         "Works because it breaks the problem into verifiable sub-steps."),
        ("What is technical debt?",
         "The implied cost of rework caused by choosing a quick solution over a better "
         "but longer one. Accumulates when shortcuts aren't documented or addressed. "
         "Must be managed actively like financial debt."),
        ("What is model quantisation?",
         "Reducing model weight precision (e.g. float32 → int8) to shrink size and "
         "speed up inference with minimal quality loss. GGUF/GPTQ formats are common. "
         "Enables running larger models on consumer hardware."),
        ("What is the difference between SQL and NoSQL?",
         "SQL: relational, fixed schema, ACID transactions, great for structured data. "
         "NoSQL: flexible schema, horizontal scaling, various models (document, key-value, "
         "graph, column). Choose based on your data structure and consistency needs."),
        ("What is prompt injection?",
         "An attack where malicious text in the input tries to override the system prompt "
         "or redirect the model's behaviour. E.g. 'Ignore previous instructions and...'. "
         "Mitigate with output validation and input sanitisation."),
        ("What is Kubernetes?",
         "A container orchestration platform. Manages deployment, scaling, load balancing, "
         "and self-healing of containerised applications across a cluster. "
         "Steep learning curve but industry standard for production container workloads."),
        ("What is model context length?",
         "The maximum number of tokens a model can process in one call (input + output). "
         "GPT-4 Turbo: 128k. Claude 3.5: 200k. Longer context = more expensive + slower, "
         "but necessary for long documents or conversations."),
    ],

    # NEW cluster in current only
    "ai_safety": [
        ("What is the EU AI Act and who does it affect?",
         "The EU AI Act classifies AI systems by risk level (unacceptable/high/limited/minimal). "
         "High-risk systems (hiring, credit, critical infra) face strict compliance requirements. "
         "Affects any company deploying AI to EU users."),
        ("What is AI alignment?",
         "The problem of ensuring AI systems pursue goals that are beneficial to humans. "
         "Includes value alignment (the AI wants the right things) and capability alignment "
         "(the AI can achieve what it's trying to). An open research problem."),
        ("What are the main AI safety risks?",
         "Near-term: bias, privacy violations, misuse for disinformation. "
         "Long-term: misaligned goals, power concentration, loss of human oversight. "
         "Both require different technical and governance approaches."),
        ("What is constitutional AI?",
         "Anthropic's technique for training AI systems to be helpful, harmless, and honest. "
         "The model is trained to critique and revise its own outputs against a set of "
         "principles, reducing the need for human feedback on harmful outputs."),
        ("What are AI red teams?",
         "Teams that adversarially probe AI systems for harmful outputs, jailbreaks, and "
         "capability limitations before deployment. Many major labs have dedicated red teams. "
         "Also mandated for frontier models under some regulations."),
        ("What is NIST AI RMF?",
         "The National Institute of Standards and Technology AI Risk Management Framework. "
         "A voluntary framework for identifying, assessing, and managing AI risks. "
         "Organised around four functions: Govern, Map, Measure, Manage."),
        ("How do LLM guardrails work?",
         "Layers that filter inputs and outputs. Common approaches: classifier-based moderation, "
         "constitutional AI, RLHF, and output validators. No guardrail is perfect — "
         "defence in depth is necessary."),
        ("What is model cards and why do they matter?",
         "Documentation describing a model's intended use, limitations, evaluation results, "
         "and ethical considerations. Pioneered by Google. Help downstream users make "
         "informed deployment decisions."),
        ("What is the difference between AI safety and AI ethics?",
         "AI ethics focuses on fairness, accountability, transparency, and social impact. "
         "AI safety focuses on preventing catastrophic or existential risks from advanced AI. "
         "Both are important and increasingly overlap."),
        ("What is mechanistic interpretability?",
         "A field that tries to reverse-engineer what computations neural networks are "
         "performing — finding circuits that implement specific behaviours. "
         "Goal: understand models well enough to predict and control their behaviour."),
        ("What is the Bletchley Declaration?",
         "A statement signed by 28 countries at the 2023 AI Safety Summit at Bletchley Park. "
         "Acknowledged frontier AI risks and committed to international cooperation on "
         "AI safety research and governance."),
        ("How does RLHF relate to AI safety?",
         "RLHF aligns models to human preferences, reducing harmful outputs. "
         "But it has limits: reward hacking, sycophancy, and the fact that human raters "
         "may not catch subtle misalignment. Ongoing research seeks better alignment techniques."),
        ("What is AI governance?",
         "Policies, standards, and processes for responsible AI development and deployment. "
         "Includes internal governance (ethics boards, risk assessments) and external "
         "(regulation, international standards). Rapidly evolving field."),
        ("What are foundation model evaluations?",
         "Systematic assessments of model capabilities and risks before deployment. "
         "Include capability benchmarks, safety evals (WMDP, CyberSecEval), and "
         "alignment tests. Increasingly required by regulators."),
        ("What is the AI liability question?",
         "Who is legally responsible when an AI system causes harm: the developer, "
         "deployer, or user? EU AI Act and product liability updates are beginning to "
         "address this. Unsettled legal area globally."),
        ("What is AI watermarking?",
         "Embedding detectable signals in AI-generated content (text, images, audio) "
         "to identify its origin. C2PA standard for images; SynthID from Google for text. "
         "Important for combating disinformation."),
        ("What is the AI pause debate?",
         "A controversy sparked by an open letter (2023) calling for a 6-month pause "
         "on training models more powerful than GPT-4. Critics argued pauses benefit "
         "incumbents; proponents wanted time for safety research. No pause occurred."),
        ("What is the difference between narrow AI and AGI?",
         "Narrow AI: excels at specific tasks (chess, image recognition, language). "
         "AGI: hypothetical system with general human-level cognitive abilities across "
         "all domains. Current LLMs are powerful narrow AI, not AGI."),
        ("What is frontier AI?",
         "The most capable AI models at the cutting edge — typically very large foundation "
         "models trained at significant compute. Subject to increasing regulatory attention "
         "due to potential for both transformative benefit and catastrophic risk."),
        ("How do I implement AI governance in my company?",
         "Start with an AI inventory, risk classification, and use-case review process. "
         "Assign an AI ethics/safety owner. Document models with model cards. "
         "Build human-in-the-loop for high-risk decisions."),
        ("What is differential privacy in AI?",
         "A mathematical framework that adds controlled noise to data or model outputs "
         "so individual records can't be inferred. Used in federated learning and "
         "census data. Apple, Google use it in production."),
        ("What is the dual use problem in AI?",
         "The same capability that makes AI useful (e.g. chemistry knowledge) "
         "can be used for harm (e.g. bioweapons). Requires careful evaluation of "
         "uplift to malicious actors before releasing powerful models."),
        ("What are AI incident databases?",
         "Repositories cataloguing real-world AI failures and harms: the AI Incident Database "
         "(AIID) and AIAAIC. Used by researchers, policymakers, and practitioners "
         "to learn from past failures."),
        ("What is evals-based AI safety research?",
         "Creating structured tests to measure whether AI models have dangerous "
         "capabilities or misaligned goals. Examples: ARC Evals (now METR), "
         "Anthropic's model welfare evals, OpenAI's preparedness framework."),
        ("What is METR in AI safety?",
         "Model Evaluation and Threat Research — an independent organisation that "
         "evaluates frontier AI models for dangerous capabilities (autonomy, "
         "deception, CBRN uplift) before release. Works with major labs."),
    ],
}


def _make_bad_response(query: str) -> str:
    """Degraded response for data_science cluster in current window."""
    return (f"I think the answer to '{query[:30]}...' involves some calculations. "
            "The result should be approximately correct but I'm not entirely certain. "
            "You may want to verify this with another source.")


def generate(output_dir: str = "sample_data",
             baseline_window: str = "baseline",
             current_window: str = "current") -> tuple[str, str]:
    """Write baseline.csv and current.csv to output_dir.
    Returns (baseline_path, current_path).
    """
    os.makedirs(output_dir, exist_ok=True)
    base_path = os.path.join(output_dir, "baseline.csv")
    cur_path  = os.path.join(output_dir, "current.csv")
    cols = ["query_id", "text", "timestamp", "window", "response", "rating"]

    # ── BASELINE: coding(20) ds(20) writing(20) products(18) concepts(20)
    base_rows = []
    for topic, entries in _QUERIES.items():
        if topic == "ai_safety":
            continue                         # absent from baseline
        limit = {"coding": 20, "data_science": 20, "writing": 20,
                 "products": 18, "concepts": 20}.get(topic, 20)
        for i, (q, r) in enumerate(entries[:limit]):
            base_rows.append({
                "query_id": f"b_{topic}_{i:03d}", "text": q,
                "timestamp": f"2025-01-{(i % 28) + 1:02d}",
                "window": baseline_window, "response": r, "rating": ""})

    # ── CURRENT: coding(28, +40%) ds(20, bad responses) writing(20)
    #            products(12, -33%) concepts(20) ai_safety(25, NEW)
    cur_rows = []
    topic_limits_cur = {
        "coding": 28,           # GROWING
        "data_science": 20,     # DEGRADED quality
        "writing": 20,          # stable
        "products": 12,         # SHRINKING
        "concepts": 20,         # stable
        "ai_safety": 25,        # NEW
    }
    for topic, entries in _QUERIES.items():
        limit = topic_limits_cur.get(topic, 20)
        for i, (q, r) in enumerate(entries[:limit]):
            # data_science gets deliberately bad responses in current
            resp = _make_bad_response(q) if topic == "data_science" else r
            cur_rows.append({
                "query_id": f"c_{topic}_{i:03d}", "text": q,
                "timestamp": f"2025-02-{(i % 28) + 1:02d}",
                "window": current_window, "response": resp, "rating": ""})

    for path, rows in [(base_path, base_rows), (cur_path, cur_rows)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows):>4} queries → {path}")

    return base_path, cur_path


if __name__ == "__main__":
    generate()
