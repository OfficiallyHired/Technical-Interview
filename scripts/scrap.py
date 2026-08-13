import hashlib
import json
import math
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

ONTOLOGY_PATHS = [
    "src/knowledge/data/ontology.core.yaml",
    "src/knowledge/data/ontology.mldl.yaml",
]

INTERN = "intern"
JUNIOR = "junior"
MID = "mid"
SENIOR = "senior"
STAFF = "staff"
LEAD = "lead"
PRINCIPAL = "principal"

SENIORITY_ORDER = [INTERN, JUNIOR, MID, SENIOR, STAFF, LEAD, PRINCIPAL]
ENTRY_LEVELS = [INTERN, JUNIOR, MID]
WORKING_LEVELS = [JUNIOR, MID, SENIOR]
ADVANCED_LEVELS = [MID, SENIOR, STAFF]
LEADERSHIP_LEVELS = [SENIOR, STAFF, LEAD, PRINCIPAL]

DEVINTERVIEW_README = "https://raw.githubusercontent.com/Devinterview-io/{}-interview-questions/main/README.md"

DEVINTERVIEW_FOUNDATION = [
    "linear-algebra",
    "probability",
    "statistics",
    "numpy",
    "pandas",
    "python",
    "python-ml",
    "sql",
    "nosql",
    "git",
    "linear-regression",
    "logistic-regression",
    "naive-bayes",
    "k-nearest-neighbors",
    "k-means-clustering",
    "cluster-analysis",
    "classification-algorithms",
    "supervised-learning",
    "unsupervised-learning",
    "cost-function",
    "gradient-descent",
    "model-evaluation",
    "bias-and-variance",
    "curse-of-dimensionality",
    "dimensionality-reduction",
    "pca",
    "feature-engineering",
    "data-processing",
    "data-analyst",
]

DEVINTERVIEW_CORE = [
    "random-forest",
    "xgboost",
    "svm",
    "ensemble-learning",
    "neural-networks",
    "deep-learning",
    "cnn",
    "rnn",
    "autoencoders",
    "gans",
    "keras",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "nlp",
    "computer-vision",
    "time-series",
    "recommendation-systems",
    "anomaly-detection",
    "data-mining",
    "transfer-learning",
    "optimization",
    "data-scientist",
    "data-engineer",
    "apache-spark",
    "hadoop",
    "mongodb",
    "genetic-algorithms",
    "api-design",
]

DEVINTERVIEW_ADVANCED = [
    "mlops",
    "llmops",
    "llms",
    "chatgpt",
    "ml-design-patterns",
    "explainable-ai",
    "reinforcement-learning",
    "q-learning",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "devops",
]

HTML_SOURCES = [
    (
        "https://www.geeksforgeeks.org/machine-learning/10-basic-machine-learning-interview-questions/",
        [INTERN, JUNIOR],
        "machine learning basics",
    ),
    (
        "https://www.geeksforgeeks.org/machine-learning/machine-learning-interview-questions/",
        ENTRY_LEVELS,
        "machine learning",
    ),
    (
        "https://www.geeksforgeeks.org/machine-learning/top-25-machine-learning-system-design-interview-questions/",
        LEADERSHIP_LEVELS,
        "ml system design",
    ),
    (
        "https://www.geeksforgeeks.org/machine-learning/comprehensive-mlops-interview-questions-from-basic-to-advanced/",
        ADVANCED_LEVELS,
        "mlops",
    ),
    (
        "https://www.geeksforgeeks.org/deep-learning/deep-learning-interview-questions/",
        WORKING_LEVELS,
        "deep learning",
    ),
    (
        "https://www.geeksforgeeks.org/nlp/nlp-interview-questions/",
        [JUNIOR, MID],
        "nlp",
    ),
    (
        "https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/",
        ADVANCED_LEVELS,
        "advanced nlp",
    ),
    (
        "https://www.geeksforgeeks.org/computer-vision/computer-vision-interview-questions/",
        WORKING_LEVELS,
        "computer vision",
    ),
    (
        "https://www.geeksforgeeks.org/artificial-intelligence/artificial-intelligenceai-interview-questions-and-answers/",
        ENTRY_LEVELS,
        "artificial intelligence",
    ),
    (
        "https://www.geeksforgeeks.org/artificial-intelligence/generative-ai-interview-question-with-answer/",
        ADVANCED_LEVELS,
        "generative ai and llm",
    ),
    (
        "https://www.geeksforgeeks.org/data-science/data-science-interview-questions-and-answers/",
        ENTRY_LEVELS,
        "data science",
    ),
    (
        "https://www.geeksforgeeks.org/data-science/statistics-interview-questions/",
        ENTRY_LEVELS,
        "statistics",
    ),
    (
        "https://www.geeksforgeeks.org/data-science/top-probabilty-interview-questions-updated-2025/",
        [INTERN, JUNIOR],
        "probability",
    ),
    (
        "https://www.geeksforgeeks.org/data-analysis/data-analyst-interview-questions-and-answers/",
        [INTERN, JUNIOR],
        "data analysis",
    ),
    (
        "https://www.geeksforgeeks.org/data-visualization/data-visualization-interview-questions/",
        ENTRY_LEVELS,
        "data visualization",
    ),
    (
        "https://www.geeksforgeeks.org/data-engineering/data-engineer-interview-questions/",
        WORKING_LEVELS,
        "data engineering",
    ),
    (
        "https://www.geeksforgeeks.org/data-engineering/top-50-data-engineering-interview-questions-and-answers/",
        ADVANCED_LEVELS,
        "data engineering",
    ),
    (
        "https://www.geeksforgeeks.org/devops/docker-interview-questions/",
        WORKING_LEVELS,
        "docker",
    ),
    (
        "https://www.geeksforgeeks.org/devops/kubernetes-interview-questions/",
        ADVANCED_LEVELS,
        "kubernetes",
    ),
    (
        "https://www.geeksforgeeks.org/devops/terraform-interview-questions/",
        ADVANCED_LEVELS,
        "infrastructure as code",
    ),
    (
        "https://www.geeksforgeeks.org/devops/devops-interview-questions/",
        WORKING_LEVELS,
        "devops and ci cd",
    ),
    (
        "https://www.geeksforgeeks.org/apache-kafka/kafka-interview-questions/",
        ADVANCED_LEVELS,
        "stream processing",
    ),
    (
        "https://www.geeksforgeeks.org/mongodb/mongodb-interview-questions/",
        [JUNIOR, MID],
        "nosql databases",
    ),
    (
        "https://www.geeksforgeeks.org/postgresql-interview-questions/",
        WORKING_LEVELS,
        "relational databases",
    ),
    (
        "https://www.geeksforgeeks.org/interview-experiences/ai-ml-ds-interview/",
        [MID],
        "ai ml ds hub",
    ),
    (
        "https://www.analyticsvidhya.com/blog/2022/03/common-a-b-testing-questions-asked-during-interviews/",
        ADVANCED_LEVELS,
        "ab testing and experiment design",
    ),
    (
        "https://letsdatascience.com/blog/statistics-hypothesis-testing-interview-questions-data-science",
        WORKING_LEVELS,
        "hypothesis testing",
    ),
    (
        "https://www.interviews.chat/questions/federated-learning-engineer",
        [SENIOR, STAFF],
        "federated learning",
    ),
    (
        "https://www.interviewnode.com/post/reinforcement-learning-interview-questions-concepts-and-example-answers",
        LEADERSHIP_LEVELS,
        "reinforcement learning",
    ),
    # Additional hosts beyond GeeksforGeeks. Each was checked to parse and tag on the
    # current ontology before being added; question counts in the trailing comment are
    # what one pass extracted at verification time. projectpro/interviewprep/roadmap.sh
    # structure their Q&A as headings, which the same extractor handles as root pages.
    (
        "https://www.projectpro.io/article/machine-learning-interview-questions-and-answers-for-2021/357",
        ENTRY_LEVELS,
        "machine learning",
    ),  # ~87
    (
        "https://www.projectpro.io/article/100-deep-learning-interview-questions-and-answers-for-2021/419",
        WORKING_LEVELS,
        "deep learning",
    ),  # ~61
    (
        "https://www.projectpro.io/article/convolutional-neural-network-interview-questions-and-answers/727",
        WORKING_LEVELS,
        "convolutional neural networks",
    ),
    (
        "https://www.projectpro.io/article/airflow-interview-questions-and-answers/685",
        WORKING_LEVELS,
        "apache airflow",
    ),  # ~48
    # ProjectPro cluster pages: one page tags many thin sub-topics at once. Each was run
    # through the parser and its thin-node lift measured before inclusion.
    (
        "https://www.projectpro.io/article/100-data-science-interview-questions-and-answers-for-2021/184",
        ENTRY_LEVELS,
        "data science",
    ),  # ~77, lifts 24 thin nodes
    (
        "https://www.projectpro.io/article/nlp-interview-questions-and-answers/439",
        WORKING_LEVELS,
        "nlp",
    ),  # tokenization, ner, translation, summarization
    (
        "https://www.projectpro.io/article/computer-vision-engineer-interview-questions/450",
        WORKING_LEVELS,
        "computer vision",
    ),  # opencv, yolo, ocr
    (
        "https://www.projectpro.io/article/llm-interview-questions-and-answers/1025",
        ADVANCED_LEVELS,
        "large language models",
    ),  # fine-tuning, rag, prompting
    (
        "https://www.projectpro.io/article/rag-interview-questions-and-answers/1065",
        ADVANCED_LEVELS,
        "retrieval augmented generation",
    ),  # +30 to rag
    (
        "https://www.projectpro.io/article/generative-ai-interview-questions-and-answers/1051",
        ADVANCED_LEVELS,
        "generative ai",
    ),  # gpt, prompting, diffusion
    (
        "https://www.projectpro.io/article/agentic-ai-interview-questions-and-answers/1127",
        ADVANCED_LEVELS,
        "agentic ai and llm agents",
    ),  # lifts 16 thin nodes
    (
        "https://www.projectpro.io/article/mlops-interview-questions-and-answers/971",
        ADVANCED_LEVELS,
        "mlops",
    ),  # mlflow, drift, registry, azure
    (
        "https://www.projectpro.io/article/time-series-interview-questions/968",
        WORKING_LEVELS,
        "time series",
    ),
    (
        "https://www.razorops.com/blog/top-100-mlops-interview-questions-and-answers",
        ADVANCED_LEVELS,
        "mlops",
    ),  # ~97
    # Previously-uncovered ontology nodes, each backed by a probe-verified dedicated Q&A
    # page (counts from one pass). SQLite is on GeeksforGeeks (a FOLLOW_HOST, so it also
    # crawls sibling DB pages); Plotly is on climbtheladder, which is not a FOLLOW_HOST, so
    # only the single page is taken. customer_segmentation is covered via INTERVIEWPREP_STATIC.
    (
        "https://www.geeksforgeeks.org/sqlite/sqlite-interview-questions-for-2024/",
        ENTRY_LEVELS,
        "sqlite",
    ),  # ~40
    (
        "https://climbtheladder.com/plotly-interview-questions/",
        ENTRY_LEVELS,
        "plotly",
    ),  # ~18
    ("https://roadmap.sh/questions/rest-api", WORKING_LEVELS, "rest api design"),  # ~37
    ("https://roadmap.sh/questions/python", ENTRY_LEVELS, "python"),
    ("https://roadmap.sh/questions/sql", ENTRY_LEVELS, "sql"),
    ("https://roadmap.sh/questions/devops", WORKING_LEVELS, "devops and ci cd"),
    # A hub, not a Q&A page: with roadmap.sh in FOLLOW_HOSTS the crawler harvests its
    # /questions/<topic> pages (system-design, kubernetes, docker, aws, git, ...) at ~60
    # questions each. ROADMAP_QUESTION_DENY gates which topics are followed, so the web-dev
    # and language sets (angular, react, spring-boot, java, ...) are never fetched -- the
    # hub costs one empty fetch for a lot of on-domain questions the explicit roots omit.
    ("https://roadmap.sh/questions", WORKING_LEVELS, "engineering interview hub"),
]

SOURCE_NODE_HINTS = {
    "https://www.analyticsvidhya.com/blog/2022/03/common-a-b-testing-questions-asked-during-interviews/": [
        "ab_testing",
        "experimental_design",
    ],
    "https://letsdatascience.com/blog/statistics-hypothesis-testing-interview-questions-data-science": [
        "hypothesis_testing",
        "experimental_design",
    ],
    "https://www.interviews.chat/questions/federated-learning-engineer": [
        "federated_learning",
        "privacy_preserving_ml",
    ],
    "https://www.projectpro.io/article/airflow-interview-questions-and-answers/685": [
        "apache_airflow"
    ],
    "https://www.projectpro.io/article/convolutional-neural-network-interview-questions-and-answers/727": [
        "convolutional_neural_network"
    ],
    "https://www.projectpro.io/article/rag-interview-questions-and-answers/1065": [
        "retrieval_augmented_generation"
    ],
    "https://www.projectpro.io/article/llm-interview-questions-and-answers/1025": [
        "large_language_model"
    ],
    "https://www.razorops.com/blog/top-100-mlops-interview-questions-and-answers": [
        "mlops"
    ],
    "https://roadmap.sh/questions/rest-api": ["rest_api", "api_design"],
    "https://www.geeksforgeeks.org/sqlite/sqlite-interview-questions-for-2024/": [
        "sqlite"
    ],
    "https://climbtheladder.com/plotly-interview-questions/": ["plotly"],
}

DEVINTERVIEW_NODE_HINTS = {
    "api-design": ["api_design", "rest_api"],
    "time-series": ["time_series_forecasting"],
    "explainable-ai": ["model_interpretability", "responsible_ai"],
    "llmops": ["mlops", "large_language_model"],
}

INTERVIEWPREP = "https://interviewprep.org/{}-interview-questions/"

# interviewprep.org's per-topic slug is predictable, but ~85% of its pages are a
# client-rendered SPA shell a static fetch reads as empty. This is the subset verified
# to return real question HTML; the SPA topics (bert, gpt, quantization, most NLP/CV
# sub-topics) are covered through the ProjectPro cluster pages instead.
INTERVIEWPREP_STATIC = {
    "fastapi": ["fastapi", "rest_api"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit_learn"],
    "keras": ["keras"],
    "opencv": ["opencv"],
    "seaborn": ["seaborn"],
    "matplotlib": ["matplotlib"],
    "linear-algebra": ["linear_algebra"],
    "calculus": ["calculus"],
    "mysql": ["mysql"],
    "elasticsearch": ["elasticsearch"],
    "databricks": ["databricks"],
    "customer-segmentation": ["customer_segmentation"],
}


def build_sources():
    sources = []
    for url, levels, focus in HTML_SOURCES:
        sources.append(
            {
                "url": url,
                "levels": list(levels),
                "focus": focus,
                "format": "html",
                "nodes": SOURCE_NODE_HINTS.get(url, []),
            }
        )
    groups = [
        (DEVINTERVIEW_FOUNDATION, ENTRY_LEVELS),
        (DEVINTERVIEW_CORE, WORKING_LEVELS),
        (DEVINTERVIEW_ADVANCED, ADVANCED_LEVELS),
    ]
    for topics, levels in groups:
        for topic in topics:
            sources.append(
                {
                    "url": DEVINTERVIEW_README.format(topic),
                    "levels": list(levels),
                    "focus": topic.replace("-", " "),
                    "format": "markdown",
                    "nodes": DEVINTERVIEW_NODE_HINTS.get(topic, []),
                }
            )
    for slug, node_hints in INTERVIEWPREP_STATIC.items():
        sources.append(
            {
                "url": INTERVIEWPREP.format(slug),
                "levels": list(WORKING_LEVELS),
                "focus": slug.replace("-", " "),
                "format": "html",
                "nodes": node_hints,
            }
        )
    return sources


ROOT_SOURCES = build_sources()
ROOT_URLS = [source["url"] for source in ROOT_SOURCES]

OUTPUT_DIR = "data/AI_QA_DS/AI_QA/"
REQUEST_DELAY_SECONDS = 1.5
REQUEST_TIMEOUT_SECONDS = 25
MAX_LINKS_PER_PAGE = 30
REQUEST_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3.0
RETRY_STATUS = {429, 500, 502, 503, 504}

MIN_QUESTION_CHARS = 12
MAX_QUESTION_CHARS = 300
MIN_ANSWER_CHARS = 90
MAX_ANSWER_CHARS = 8000
MIN_SURFACE_CHARS = 3
MAX_ANCESTOR_DEPTH = 6

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 64
TOPIC_METHOD_HYBRID = "hybrid"
TOPIC_METHOD_LEXICAL = "lexical_graph"

QUERY_ANSWER_PREFIX_CHARS = 400
ANSWER_LEAD_CHARS = 160
ANSWER_ONLY_PENALTY = 0.45
MAX_TOPICS_PER_QUESTION = 6
SEMANTIC_CANDIDATE_COUNT = 12
COHERENCE_SEED_COUNT = 3
COHERENCE_MAX_DISTANCE = 3
COHERENCE_FLOOR = 0.1

FIELD_WEIGHT_QUESTION = 3.0
FIELD_WEIGHT_LEAD = 1.0
FIELD_WEIGHT_BODY = 0.35
FREQUENCY_WEIGHT = 0.3

HYBRID_WEIGHTS = {"semantic": 0.55, "lexical": 0.30, "coherence": 0.15}
LEXICAL_WEIGHTS = {"semantic": 0.0, "lexical": 0.70, "coherence": 0.30}
TOPIC_THRESHOLD_HYBRID = 0.32
TOPIC_THRESHOLD_LEXICAL = 0.38
HINT_BONUS = 0.5

SURFACE_DENYLIST = {"doe", "cart", "sac", "ray", "lime", "ort", "pil", "yarn"}

MARKDOWN_HOSTS = {"raw.githubusercontent.com"}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

HEADING_LEVELS = {"h2": 2, "h3": 3, "h4": 4}
CONTENT_TAGS = ["p", "li", "pre", "blockquote", "table"]
CODE_TAGS = {"pre"}
STRIP_TAGS = [
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "noscript",
    "svg",
    "iframe",
]

LINK_SLUG_MARKERS = ("interview-question", "interview-answer")

FOLLOW_HOSTS = {"www.geeksforgeeks.org", "www.projectpro.io", "roadmap.sh"}

# roadmap.sh publishes a /questions/<topic> set per technology and links all of them from
# every page's sidebar, reaching far past AI/CS into front-end and language trivia. These
# topics are pure software/web dev, not foundations for an ML/MLOps role, so the crawler
# never follows them. The list mirrors the off-domain topics an audit found being force-
# tagged onto AI nodes; anything missed here still has to clear the topic threshold at
# scoring time, so a stray page yields no forced label -- it simply produces no records.
ROADMAP_QUESTION_DENY = {
    "angular",
    "react",
    "vue",
    "svelte",
    "javascript",
    "typescript",
    "nodejs",
    "java",
    "spring-boot",
    "golang",
    "go",
    "cpp",
    "c",
    "csharp",
    "dotnet",
    "php",
    "rust",
    "ruby",
    "kotlin",
    "swift",
    "frontend",
    "backend",
    "full-stack",
    "html",
    "css",
    "tailwind",
}

MAX_CONTAINER_CANDIDATES = 6

EXCLUDED_PATH_MARKERS = {
    "tag",
    "author",
    "wp-content",
    "wp-login",
    "category",
    "explore",
    "premium",
    "courses",
    "batch",
    "videos",
    "quiz",
    "user",
    "profile",
}

EXCLUDED_SLUG_MARKERS = ("coding", "puzzle", "aptitude", "dsa", "sql-query")

QUESTION_STARTERS = {
    "what",
    "why",
    "how",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "explain",
    "define",
    "describe",
    "compare",
    "contrast",
    "differentiate",
    "discuss",
    "list",
    "name",
    "state",
    "mention",
    "give",
    "outline",
    "walk",
    "design",
    "imagine",
    "suppose",
    "is",
    "are",
    "can",
    "do",
    "does",
    "should",
    "would",
    "could",
    "will",
}

CODING_QUESTION_PATTERNS = [
    r"\bwrite\s+(?:a|an|the)?\s*(?:python|sql|simple)?\s*(?:program|code|function|script|query|class|snippet)\b",
    r"\bcode\s+(?:snippet|example|for|to)\b",
    r"\bsyntax\s+(?:of|for|to)\b",
    r"\boutput\s+of\s+the\s+(?:following|below|given)\b",
    r"\bimplement\b[^?]{0,60}\b(?:in|using|with)\s+(?:python|numpy|pandas|pytorch|tensorflow|keras|scikit|sklearn|sql)\b",
    r"\bcoding\s+(?:question|round|problem|challenge)\b",
    r"\bhow\s+(?:do|would|can)\s+you\s+(?:code|program)\b",
    r"\b(?:sql|pandas|numpy)\s+quer(?:y|ies)\s+to\b",
    r"\bdebug\s+the\s+(?:following|below|given)\b",
]

DEPTH_PATTERNS = [
    r"\bdesign\b",
    r"\barchitect",
    r"\bat\s+scale\b",
    r"\bscal(?:e|ing|ability)\b",
    r"\btrade[\s\-]?offs?\b",
    r"\bproduction\b",
    r"\bpost[\s\-]?mortem\b",
    r"\bincident\b",
    r"\broot\s+cause\b",
    r"\bmigrat",
    r"\bcost\b",
    r"\blatency\s+budget\b",
    r"\bsla\b",
    r"\bgovernance\b",
    r"\bcompliance\b",
    r"\bstrategy\b",
    r"\broadmap\b",
    r"\bmentor",
    r"\bstakeholder",
    r"\bteam\b",
    r"\borganis|organiz\w*\s+(?:wide|level)\b",
    r"\bend[\s\-]to[\s\-]end\b",
    r"\bhow\s+would\s+you\s+(?:build|approach|handle|decide|choose)\b",
    r"\bwhen\s+would\s+you\s+(?:choose|prefer|avoid)\b",
    r"\bfailure\s+modes?\b",
    r"\bbottleneck",
    r"\bthroughput\b",
    r"\bhigh[\s\-]availability\b",
]

FOUNDATION_PATTERNS = [
    r"^what\s+is\b",
    r"^what\s+are\b",
    r"^define\b",
    r"^name\b",
    r"^list\b",
    r"^which\b",
    r"\bdifference\s+between\b",
    r"^explain\s+the\s+(?:term|concept)\b",
]

CONTAINER_CANDIDATES = [
    ("div", {"class": "text"}),
    ("div", {"class": "entry-content"}),
    ("div", {"class": "post-content"}),
    ("div", {"class": "article-content"}),
    ("article", None),
    ("main", None),
    ("div", {"class": "content"}),
    ("body", None),
]

_page_cache = {}


def slugify(url):
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    if parts and parts[-1].lower() in ("readme.md", "main", "master"):
        parts = parts[:-1]
    slug = parts[-1] if parts else "article"
    if slug in ("main", "master") and len(parts) > 1:
        slug = parts[-2]
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", slug).strip("-").lower() or "article"


def normalize_url(url):
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def clean_text(value):
    return re.sub(r"\s+", " ", value or "").strip()


def order_levels(levels):
    return [level for level in SENIORITY_ORDER if level in set(levels)]


def load_ontology(paths):
    nodes = {}
    broader = {}
    adjacency = {}
    for path in paths:
        target = Path(path)
        if not target.exists():
            continue
        data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        pack = data.get("pack") or target.stem
        for node in data.get("nodes") or []:
            node_id = node.get("id")
            if not node_id:
                continue
            nodes[node_id] = {
                "id": node_id,
                "label": node.get("label") or node_id,
                "category": node.get("category") or "concept",
                "pack": pack,
                "aliases": node.get("aliases") or [],
                "definition": node.get("definition") or "",
            }
        for edge in data.get("edges") or []:
            source = edge.get("from")
            target_id = edge.get("to")
            if not source or not target_id:
                continue
            if edge.get("kind") == "broader":
                broader.setdefault(source, []).append(target_id)
            adjacency.setdefault(source, set()).add(target_id)
            adjacency.setdefault(target_id, set()).add(source)
    return nodes, broader, adjacency


def build_matchers(nodes):
    surfaces = {}
    for node_id, node in nodes.items():
        forms = set(node["aliases"])
        forms.add(node["label"])
        forms.add(node_id.replace("_", " "))
        for form in forms:
            surface = clean_text(str(form)).lower()
            if len(surface) < MIN_SURFACE_CHARS or surface in SURFACE_DENYLIST:
                continue
            surfaces.setdefault(surface, node_id)
    matchers = []
    for surface in sorted(surfaces, key=len, reverse=True):
        tokens = [token for token in re.split(r"[\s\-/]+", surface) if token]
        if not tokens:
            continue
        core = r"[\s\-/]+".join(re.escape(token) for token in tokens)
        pattern = re.compile(r"(?<![a-z0-9])" + core + r"s?(?![a-z0-9])")
        matchers.append((pattern, surfaces[surface], tokens[0]))
    return matchers


def count_surfaces(text, matchers):
    buffer = text.lower()
    counts = {}
    for pattern, node_id, probe in matchers:
        if probe not in buffer:
            continue
        buffer, hits = pattern.subn(
            lambda item: " " * (item.end() - item.start()), buffer
        )
        if hits:
            counts[node_id] = counts.get(node_id, 0) + hits
    return counts


def lexical_scores(question, answer, matchers):
    lead = answer[:ANSWER_LEAD_CHARS]
    body = answer[ANSWER_LEAD_CHARS:]
    question_hits = count_surfaces(question, matchers)
    fields = (
        (question_hits, FIELD_WEIGHT_QUESTION),
        (count_surfaces(lead, matchers), FIELD_WEIGHT_LEAD),
        (count_surfaces(body, matchers), FIELD_WEIGHT_BODY),
    )
    best = {}
    hits = {}
    for counts, weight in fields:
        for node_id, count in counts.items():
            if weight > best.get(node_id, 0.0):
                best[node_id] = weight
            hits[node_id] = hits.get(node_id, 0) + count
    raw = {}
    for node_id, weight in best.items():
        value = weight * (1.0 + FREQUENCY_WEIGHT * math.log(1 + hits[node_id], 2))
        if node_id not in question_hits:
            value *= ANSWER_ONLY_PENALTY
        raw[node_id] = value
    if not raw:
        return {}, set()
    ceiling = max(raw.values())
    return {node_id: value / ceiling for node_id, value in raw.items()}, set(
        question_hits
    )


def build_node_documents(nodes):
    documents = {}
    for node_id, node in nodes.items():
        parts = [node["label"]]
        if node["definition"]:
            parts.append(node["definition"])
        if node["aliases"]:
            parts.append(
                "Also known as " + ", ".join(str(alias) for alias in node["aliases"])
            )
        parts.append("Topic category " + node["category"])
        documents[node_id] = ". ".join(parts)
    return documents


def load_encoder():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception as error:
        print(
            "semantic topics disabled, sentence-transformers unavailable: " + str(error)
        )
        return None
    try:
        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as error:
        print("semantic topics disabled, model load failed: " + str(error))
        return None
    print("semantic topics enabled with " + EMBEDDING_MODEL_NAME)
    return encoder


def encode_texts(encoder, texts):
    return encoder.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def query_text(question, answer):
    return question + " " + answer[:QUERY_ANSWER_PREFIX_CHARS]


def semantic_similarity(encoder, candidates, node_documents):
    import numpy

    node_ids = sorted(node_documents)
    node_vectors = encode_texts(
        encoder, [node_documents[node_id] for node_id in node_ids]
    )
    query_vectors = encode_texts(
        encoder, [query_text(item["question"], item["answer"]) for item in candidates]
    )
    similarity = numpy.asarray(query_vectors) @ numpy.asarray(node_vectors).T
    rows = []
    for index in range(len(candidates)):
        row = similarity[index]
        rows.append(
            {
                node_ids[position]: float(row[position])
                for position in range(len(node_ids))
            }
        )
    return rows


def graph_distances(adjacency, seeds, limit):
    distances = {}
    frontier = []
    for seed in seeds:
        distances[seed] = 0
        frontier.append(seed)
    depth = 0
    while frontier and depth < limit:
        depth += 1
        following = []
        for current in frontier:
            for neighbour in adjacency.get(current, ()):
                if neighbour in distances:
                    continue
                distances[neighbour] = depth
                following.append(neighbour)
        frontier = following
    return distances


def coherence_scores(candidate_ids, base_scores, adjacency, seed_pool):
    eligible = [node_id for node_id in candidate_ids if node_id in seed_pool]
    if not eligible:
        eligible = list(candidate_ids)
    ranked = sorted(
        eligible, key=lambda node_id: base_scores.get(node_id, 0.0), reverse=True
    )
    seeds = ranked[:COHERENCE_SEED_COUNT]
    distances = graph_distances(adjacency, seeds, COHERENCE_MAX_DISTANCE)
    scores = {}
    for node_id in candidate_ids:
        distance = distances.get(node_id)
        if distance is None:
            scores[node_id] = COHERENCE_FLOOR
        else:
            scores[node_id] = 1.0 / (1.0 + distance)
    return scores


def score_topics(
    candidate, similarity_row, matchers, adjacency, nodes, weights, threshold
):
    lexical, anchored = lexical_scores(
        candidate["question"], candidate["answer"], matchers
    )
    hints = [node_id for node_id in candidate.get("hints") or [] if node_id in nodes]
    candidate_ids = set(lexical)
    candidate_ids.update(hints)
    if similarity_row:
        ordered = sorted(
            similarity_row, key=lambda node_id: similarity_row[node_id], reverse=True
        )
        candidate_ids.update(ordered[:SEMANTIC_CANDIDATE_COUNT])
    if not candidate_ids:
        return [], {}, {}

    base = {}
    for node_id in candidate_ids:
        semantic = max(0.0, similarity_row.get(node_id, 0.0)) if similarity_row else 0.0
        base[node_id] = weights["semantic"] * semantic + weights[
            "lexical"
        ] * lexical.get(node_id, 0.0)

    seed_pool = anchored or set(candidate_ids)
    coherence = coherence_scores(candidate_ids, base, adjacency, seed_pool)
    final = {}
    for node_id in candidate_ids:
        value = base[node_id] + weights["coherence"] * coherence[node_id]
        if node_id in hints:
            value += HINT_BONUS
        final[node_id] = value

    ranked = sorted(candidate_ids, key=lambda node_id: final[node_id], reverse=True)
    kept = [node_id for node_id in ranked if final[node_id] >= threshold][
        :MAX_TOPICS_PER_QUESTION
    ]
    # No forced fallback. A question whose best topic scores below threshold has no genuine
    # ontology match, so it is dropped (finalize_records skips a candidate with no topics)
    # rather than pinned to the nearest AI node. Pinning ranked[:1] here is what tagged
    # off-domain questions -- React as actor_critic, Angular as model_monitoring, JavaScript
    # as object_detection -- and forced 600+ software-dev questions into an AI/CS dataset.
    rejected = [node_id for node_id in ranked if node_id not in kept][
        :MAX_TOPICS_PER_QUESTION
    ]
    scores = {node_id: round(final[node_id], 4) for node_id in kept}
    rejected_scores = {node_id: round(final[node_id], 4) for node_id in rejected}
    return kept, scores, rejected_scores


def expand_ancestors(topics, broader):
    ancestors = []
    frontier = list(topics)
    depth = 0
    while frontier and depth < MAX_ANCESTOR_DEPTH:
        next_frontier = []
        for node_id in frontier:
            for parent in broader.get(node_id, []):
                if parent in topics or parent in ancestors:
                    continue
                ancestors.append(parent)
                next_frontier.append(parent)
        frontier = next_frontier
        depth += 1
    return ancestors


def group_by_category(topics, nodes):
    grouped = {}
    for node_id in topics:
        node = nodes.get(node_id)
        if not node:
            continue
        grouped.setdefault(node["category"], []).append(node_id)
    return grouped


def assign_seniority(question, answer, base_levels):
    levels = set(base_levels)
    lowered = question.lower()
    if any(re.search(pattern, lowered) for pattern in DEPTH_PATTERNS):
        levels.update(LEADERSHIP_LEVELS)
    if (
        any(re.search(pattern, lowered) for pattern in FOUNDATION_PATTERNS)
        and len(answer) < 1200
    ):
        levels.update([INTERN, JUNIOR])
    if len(answer) > 3500:
        levels.add(SENIOR)
    if not levels:
        levels.add(MID)
    return order_levels(levels)


def strip_noise(soup):
    for name in STRIP_TAGS:
        for element in soup.find_all(name):
            element.decompose()
    return soup


def score_container(element):
    score = 0
    for name in HEADING_LEVELS:
        for heading in element.find_all(name):
            text = strip_question_number(clean_text(heading.get_text(" ", strip=True)))
            if is_question(text):
                score += 1
    return score


def find_article_container(soup):
    best = None
    best_score = -1
    for name, attrs in CONTAINER_CANDIDATES:
        found = soup.find_all(name, attrs=attrs) if attrs else soup.find_all(name)
        for element in found[:MAX_CONTAINER_CANDIDATES]:
            score = score_container(element)
            if score > best_score:
                best_score = score
                best = element
    if best is None:
        return soup.body or soup
    return best


def table_to_text(table):
    rows = []
    for row in table.find_all("tr"):
        cells = [
            clean_text(cell.get_text(" ", strip=True))
            for cell in row.find_all(["td", "th"])
        ]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def strip_question_number(text):
    text = re.sub(
        r"^\s*(?:q(?:uestion)?\s*[\.\)\:\-]?\s*)?\d+\s*[\.\)\:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip().strip("*_").strip()


def is_question(text):
    if not MIN_QUESTION_CHARS <= len(text) <= MAX_QUESTION_CHARS:
        return False
    lowered = text.lower()
    # A page/section title, not a question. Left untreated one of these opens a heading
    # that swallows every real question beneath it -- an h2 "List of 70 Kafka Interview
    # Questions with Answers" sitting above a run of h3 questions took the whole page as
    # its own answer, blew past MAX_ANSWER_CHARS, and dropped all 70.
    if "interview question" in lowered or lowered.startswith("list of "):
        return False
    if lowered.endswith("?"):
        return True
    if "difference between" in lowered or "vs " in lowered:
        return True
    words = re.findall(r"[a-z]+", lowered)
    return bool(words) and words[0] in QUESTION_STARTERS


def is_coding_question(text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in CODING_QUESTION_PATTERNS)


def leading_bold_text(element):
    child = element.find(["strong", "b"], recursive=True)
    if child is None:
        return None
    bold = clean_text(child.get_text(" ", strip=True))
    if not bold:
        return None
    whole = clean_text(element.get_text(" ", strip=True))
    if not whole.startswith(bold[:20]):
        return None
    remainder = whole[len(bold) :].strip(" :-")
    return bold, remainder


def collect_html_blocks(container, bold_as_heading=False):
    blocks = []
    targets = list(HEADING_LEVELS) + CONTENT_TAGS
    for element in container.find_all(targets):
        if element.find_parent(CONTENT_TAGS) is not None:
            continue
        if element.name in HEADING_LEVELS:
            text = clean_text(element.get_text(" ", strip=True))
            if text:
                blocks.append(("heading", HEADING_LEVELS[element.name], text))
            continue
        if element.name == "table":
            text = table_to_text(element)
            if text:
                blocks.append(("content", "table", text))
            continue
        text = clean_text(element.get_text(" ", strip=True))
        if not text:
            continue
        if bold_as_heading and element.name in ("p", "li"):
            parts = leading_bold_text(element)
            if parts and is_question(strip_question_number(parts[0])):
                blocks.append(("heading", 3, parts[0]))
                if parts[1]:
                    blocks.append(("content", "p", parts[1]))
                continue
        blocks.append(("content", element.name, text))
    return blocks


def clean_markdown_inline(text):
    text = re.sub(r"!\[[^\]]*\]\([^\)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^\)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("`", "")
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<![a-zA-Z0-9])_([^_]+)_(?![a-zA-Z0-9])", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return clean_text(text)


def collect_markdown_blocks(source, bold_as_heading=False):
    blocks = []
    in_code = False
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            if in_code:
                blocks.append(("content", "pre", "code"))
            continue
        if in_code or not stripped:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = min(max(len(heading.group(1)), 2), 4)
            text = clean_markdown_inline(heading.group(2))
            if text:
                blocks.append(("heading", level, text))
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [
                clean_markdown_inline(cell) for cell in stripped.strip("|").split("|")
            ]
            cells = [cell for cell in cells if cell and not set(cell) <= set("-: ")]
            if cells:
                blocks.append(("content", "table", " | ".join(cells)))
            continue
        item = re.match(r"^(?:[-*+]|\d+\.)\s+(.*)$", stripped)
        if item:
            text = clean_markdown_inline(item.group(1))
            if text:
                blocks.append(("content", "li", text))
            continue
        text = clean_markdown_inline(stripped.lstrip(">").strip())
        if not text:
            continue
        if bold_as_heading:
            bold = re.match(r"^\*\*(.+?)\*\*\s*(.*)$", stripped)
            if bold:
                candidate = clean_markdown_inline(bold.group(1))
                if is_question(strip_question_number(candidate)):
                    blocks.append(("heading", 3, candidate))
                    remainder = clean_markdown_inline(bold.group(2))
                    if remainder:
                        blocks.append(("content", "p", remainder))
                    continue
        blocks.append(("content", "p", text))
    return blocks


def render_answer(buffer):
    lines = []
    code_removed = False
    has_table = False
    for tag, text in buffer:
        if tag in CODE_TAGS:
            code_removed = True
            continue
        if tag == "li":
            lines.append("- " + text)
        elif tag == "table":
            has_table = True
            lines.append(text)
        else:
            lines.append(text)
    return "\n".join(lines).strip(), code_removed, has_table


def build_candidate(question, buffer, section, source):
    if is_coding_question(question):
        return None
    answer, code_removed, has_table = render_answer(buffer)
    if not MIN_ANSWER_CHARS <= len(answer) <= MAX_ANSWER_CHARS:
        return None
    return {
        "id": hashlib.sha1(
            re.sub(r"[^a-z0-9]+", "", question.lower()).encode("utf-8")
        ).hexdigest()[:16],
        "question": question,
        "answer": answer,
        "section": section,
        "source_url": source["url"],
        "source_title": source.get("title"),
        "source_focus": source.get("focus"),
        "seniority": assign_seniority(question, answer, source.get("levels") or [MID]),
        "hints": list(source.get("nodes") or []),
        "answer_chars": len(answer),
        "has_table": has_table,
        "code_removed": code_removed,
    }


def finalize_records(candidates, nodes, matchers, broader, adjacency, encoder):
    if not candidates:
        return [], TOPIC_METHOD_LEXICAL
    documents = build_node_documents(nodes)
    rows = None
    method = TOPIC_METHOD_LEXICAL
    weights = LEXICAL_WEIGHTS
    threshold = TOPIC_THRESHOLD_LEXICAL
    if encoder is not None:
        try:
            rows = semantic_similarity(encoder, candidates, documents)
            method = TOPIC_METHOD_HYBRID
            weights = HYBRID_WEIGHTS
            threshold = TOPIC_THRESHOLD_HYBRID
        except Exception as error:
            print("semantic scoring failed, falling back to lexical: " + str(error))
            rows = None

    records = []
    for index, candidate in enumerate(candidates):
        similarity_row = rows[index] if rows else None
        topics, scores, rejected = score_topics(
            candidate, similarity_row, matchers, adjacency, nodes, weights, threshold
        )
        if not topics:
            continue
        packs = []
        for node_id in topics:
            pack = nodes[node_id]["pack"]
            if pack not in packs:
                packs.append(pack)
        record = {
            "id": candidate["id"],
            "question": candidate["question"],
            "answer": candidate["answer"],
            "section": candidate["section"],
            "source_url": candidate["source_url"],
            "source_title": candidate["source_title"],
            "source_focus": candidate["source_focus"],
            "seniority": candidate["seniority"],
            "primary_topic": topics[0],
            "topics": topics,
            "topic_labels": [nodes[node_id]["label"] for node_id in topics],
            "topic_scores": scores,
            "rejected_topics": rejected,
            "topic_method": method,
            "categories": group_by_category(topics, nodes),
            "ancestors": expand_ancestors(topics, broader),
            "packs": packs,
            "answer_chars": candidate["answer_chars"],
            "has_table": candidate["has_table"],
            "code_removed": candidate["code_removed"],
        }
        records.append(record)
    return records, method


def records_from_blocks(blocks, source):
    records = []
    section = None
    question = None
    question_level = None
    buffer = []
    for kind, meta, text in blocks:
        if kind == "content":
            if question is not None:
                buffer.append((meta, text))
            continue
        if question is not None and meta > question_level:
            buffer.append(("p", text))
            continue
        if question is not None:
            record = build_candidate(question, buffer, section, source)
            if record:
                records.append(record)
        buffer = []
        candidate = strip_question_number(text)
        if is_question(candidate):
            question = candidate
            question_level = meta
        else:
            question = None
            question_level = None
            section = candidate
    if question is not None:
        record = build_candidate(question, buffer, section, source)
        if record:
            records.append(record)
    return records


def is_followable_link(url, root_url):
    parsed = urlparse(url)
    if parsed.netloc != urlparse(root_url).netloc:
        return False
    if parsed.netloc not in FOLLOW_HOSTS:
        return False
    if normalize_url(url) == normalize_url(root_url):
        return False
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return False
    if any(part in EXCLUDED_PATH_MARKERS for part in parts):
        return False
    if any(marker in part for part in parts for marker in EXCLUDED_SLUG_MARKERS):
        return False
    # roadmap.sh keeps each Q&A at /questions/<topic>; the marker is the path segment,
    # not the slug. Follow the on-domain topics and skip the web-dev/language ones so the
    # crawler never harvests them from a sibling page's sidebar.
    if parsed.netloc == "roadmap.sh":
        return parts[0] == "questions" and parts[1] not in ROADMAP_QUESTION_DENY
    # GeeksforGeeks and ProjectPro both spell "interview-questions" in a path segment,
    # but ProjectPro's trailing segment is a numeric id -- scan every segment, not the
    # last one only.
    return any(marker in part for part in parts for marker in LINK_SLUG_MARKERS)


def extract_links(container, page_url):
    links = []
    seen = set()
    for anchor in container.find_all("a", href=True):
        absolute = normalize_url(urljoin(page_url, anchor["href"]))
        if absolute in seen:
            continue
        seen.add(absolute)
        if is_followable_link(absolute, page_url):
            links.append(absolute)
    return links


def detect_format(url, declared):
    if declared:
        return declared
    return "markdown" if urlparse(url).netloc in MARKDOWN_HOSTS else "html"


def get_with_retry(target):
    """GET with a few backed-off retries on transient failures.

    Connection resets, read timeouts and 429/5xx are what cost whole pages on a long
    crawl -- three of them failed the last run for no reason but load. Permanent 4xx
    (a dead link, a 403 block) raise immediately, so a bad URL is not retried nine times.
    """
    last_error = None
    for attempt in range(REQUEST_RETRIES):
        try:
            response = requests.get(
                target, headers=HEADERS, timeout=REQUEST_TIMEOUT_SECONDS
            )
        except (requests.ConnectionError, requests.Timeout) as error:
            last_error = error
        else:
            if response.status_code not in RETRY_STATUS:
                response.raise_for_status()
                return response
            last_error = requests.HTTPError(f"{response.status_code} from {target}")
        if attempt + 1 < REQUEST_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
    raise last_error  # type: ignore


def fetch_page(url, page_format):
    target = normalize_url(url)
    if target in _page_cache:
        return _page_cache[target]
    response = get_with_retry(target)
    if page_format == "markdown":
        body = response.text
        heading = re.search(r"^#\s+(.*)$", body, re.MULTILINE)
        payload = {
            "url": target,
            "format": "markdown",
            "title": clean_markdown_inline(heading.group(1)) if heading else None,
            "source": body,
            "container": None,
        }
    else:
        soup = strip_noise(BeautifulSoup(response.text, "html.parser"))
        heading = soup.find("h1")
        payload = {
            "url": target,
            "format": "html",
            "title": clean_text(heading.get_text(" ", strip=True)) if heading else None,
            "source": None,
            "container": find_article_container(soup),
        }
    _page_cache[target] = payload
    time.sleep(REQUEST_DELAY_SECONDS)
    return payload


def scrape_source(source):
    page_format = detect_format(source["url"], source.get("format"))
    page = fetch_page(source["url"], page_format)
    resolved = dict(source)
    resolved["url"] = page["url"]
    resolved["title"] = page["title"]

    # Collect both parsing passes and union them. The plain pass reads ## / <h_>
    # headings as questions; the bold pass also promotes leading **bold** lines. On
    # many pages the two find different questions, so taking both (deduped, plain pass
    # winning collisions since it runs first) yields more than stopping at the first.
    records = []
    seen_ids = set()
    for bold_mode in (False, True):
        if page["format"] == "markdown":
            blocks = collect_markdown_blocks(page["source"], bold_mode)
        else:
            blocks = collect_html_blocks(page["container"], bold_mode)
        for record in records_from_blocks(blocks, resolved):
            if record["id"] not in seen_ids:
                seen_ids.add(record["id"])
                records.append(record)

    links = []
    if page["format"] == "html":
        links = extract_links(page["container"], page["url"])
    return records, links


def build_coverage(records, nodes):
    counts = {}
    levels = {}
    categories = {}
    primary = {}
    for record in records:
        primary[record["primary_topic"]] = primary.get(record["primary_topic"], 0) + 1
        for node_id in record["topics"]:
            counts[node_id] = counts.get(node_id, 0) + 1
            category = nodes[node_id]["category"]
            categories[category] = categories.get(category, 0) + 1
        for level in record["seniority"]:
            levels[level] = levels.get(level, 0) + 1
    covered = sorted(counts, key=lambda node_id: counts[node_id], reverse=True)
    uncovered = sorted(node_id for node_id in nodes if node_id not in counts)
    return {
        "ontology_nodes": len(nodes),
        "covered_nodes": len(covered),
        "uncovered_nodes": len(uncovered),
        "topics_per_question": round(
            sum(len(record["topics"]) for record in records) / max(len(records), 1), 2
        ),
        "primary_topic_counts": dict(
            sorted(primary.items(), key=lambda item: item[1], reverse=True)
        ),
        "questions_by_seniority": {
            level: levels.get(level, 0) for level in SENIORITY_ORDER
        },
        "questions_by_category": categories,
        "question_count_by_node": {node_id: counts[node_id] for node_id in covered},
        "uncovered": uncovered,
    }


def write_outputs(records, manifest, coverage, output_dir):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    by_source = root / "by_source"
    by_source.mkdir(parents=True, exist_ok=True)

    with (root / "interview_questions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    (root / "interview_questions.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for stale in by_source.glob("*.json"):
        stale.unlink()
    grouped = {}
    for record in records:
        grouped.setdefault(slugify(record["source_url"]), []).append(record)
    for slug, items in grouped.items():
        (by_source / (slug + ".json")).write_text(
            json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    (root / "_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (root / "_coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run(sources=None, output_dir=OUTPUT_DIR, max_links=MAX_LINKS_PER_PAGE):
    sources = sources or ROOT_SOURCES
    nodes, broader, adjacency = load_ontology(ONTOLOGY_PATHS)
    if not nodes:
        raise ValueError("no ontology nodes loaded from " + ", ".join(ONTOLOGY_PATHS))
    matchers = build_matchers(nodes)

    candidates = []
    seen_ids = set()
    visited = set()
    manifest = {
        "pages": [],
        "record_count": 0,
        "ontology_nodes": len(nodes),
        "source_count": len(sources),
    }

    def absorb(new_records):
        added = 0
        for record in new_records:
            if record["id"] in seen_ids:
                continue
            seen_ids.add(record["id"])
            candidates.append(record)
            added += 1
        return added

    for source in sources:
        target = normalize_url(source["url"])
        if target in visited:
            continue
        visited.add(target)
        entry = {
            "url": target,
            "role": "root",
            "focus": source.get("focus"),
            "status": "ok",
            "records": 0,
        }
        print("root: " + target)
        try:
            page_records, links = scrape_source(source)
        except Exception as error:
            entry["status"] = "failed: " + str(error)
            manifest["pages"].append(entry)
            print("  failed: " + str(error))
            continue
        entry["records"] = absorb(page_records)
        manifest["pages"].append(entry)
        print("  kept {} questions".format(entry["records"]))

        for link_url in links[:max_links]:
            if link_url in visited:
                continue
            visited.add(link_url)
            child_source = dict(source)
            child_source["url"] = link_url
            # A crawled sibling is a different page, so it must not inherit the parent's
            # page-specific hints or focus. Inheriting them is what forced the Airflow
            # root's apache_airflow hint onto every question on its crawled Kafka and
            # Big-Data siblings (Znodes, ZooKeeper quorum, "7 V's of Big Data" all came
            # back tagged apache_airflow). Give the child only the hints registered for
            # its own URL, if any -- and let its topics otherwise be earned lexically.
            child_source["nodes"] = SOURCE_NODE_HINTS.get(link_url, [])
            child_source["focus"] = None
            child = {
                "url": link_url,
                "role": "linked",
                "parent": target,
                "status": "ok",
                "records": 0,
            }
            print("  link: " + link_url)
            try:
                link_records, _ = scrape_source(child_source)
            except Exception as error:
                child["status"] = "failed: " + str(error)
                manifest["pages"].append(child)
                print("    failed: " + str(error))
                continue
            child["records"] = absorb(link_records)
            manifest["pages"].append(child)
            print("    kept {} questions".format(child["records"]))

    print(f"collected {len(candidates)} candidate questions, assigning topics")
    records, method = finalize_records(
        candidates, nodes, matchers, broader, adjacency, load_encoder()
    )

    kept_by_source = {}
    for record in records:
        kept_by_source[record["source_url"]] = (
            kept_by_source.get(record["source_url"], 0) + 1
        )
    for entry in manifest["pages"]:
        entry["candidates"] = entry.pop("records", 0)
        entry["records"] = kept_by_source.get(entry["url"], 0)

    manifest["record_count"] = len(records)
    manifest["candidate_count"] = len(candidates)
    manifest["topic_method"] = method
    coverage = build_coverage(records, nodes)
    write_outputs(records, manifest, coverage, output_dir)
    print(
        "done: {} questions ({} candidates), {}/{} nodes covered, topics via {}".format(
            len(records),
            len(candidates),
            coverage["covered_nodes"],
            coverage["ontology_nodes"],
            method,
        )
    )
    for level in SENIORITY_ORDER:
        print("  {}: {}".format(level, coverage["questions_by_seniority"][level]))
    return records


if __name__ == "__main__":
    run()
