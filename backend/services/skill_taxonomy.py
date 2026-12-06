"""Seed taxonomy for the `skill_aliases` table: canonical name -> known aliases.

Canonical names are lowercase. Every canonical name is also an alias of itself.
Extend freely; `python -m backend.db.init_db --seed` upserts these rows.
"""

SKILL_TAXONOMY: dict[str, list[str]] = {
    # Languages
    "python": ["python3", "py", "python 3", "python2"],
    "java": ["java8", "java 8", "java 11", "java 17", "core java"],
    "javascript": ["js", "ecmascript", "es6", "es2015", "vanilla js"],
    "typescript": ["ts"],
    "c++": ["cpp", "c plus plus"],
    "c#": ["csharp", "c sharp"],
    "c": ["c language", "ansi c"],
    "go": ["golang", "go lang"],
    "rust": ["rustlang"],
    "kotlin": [],
    "swift": [],
    "scala": [],
    "ruby": [],
    "php": [],
    "r": ["r language", "r programming", "rstudio"],
    "matlab": [],
    "sql": ["structured query language", "t-sql", "tsql", "pl/sql", "plsql"],
    "bash": ["shell scripting", "shell", "bash scripting", "unix shell"],
    "html": ["html5"],
    "css": ["css3"],
    # Frontend
    "react": ["reactjs", "react.js", "react js"],
    "angular": ["angularjs", "angular.js", "angular 2+"],
    "vue": ["vuejs", "vue.js", "vue js"],
    "next.js": ["nextjs", "next js"],
    "redux": [],
    "tailwind css": ["tailwind", "tailwindcss"],
    "streamlit": [],
    # Backend frameworks
    "node.js": ["nodejs", "node", "node js"],
    "express": ["expressjs", "express.js"],
    "django": [],
    "flask": [],
    "fastapi": ["fast api"],
    "spring boot": ["springboot", "spring"],
    ".net": ["dotnet", "asp.net", "asp.net core", ".net core"],
    "ruby on rails": ["rails", "ror"],
    "graphql": [],
    "rest api": ["rest", "restful", "restful api", "rest apis", "restful apis"],
    "grpc": [],
    "microservices": ["micro services", "microservice architecture"],
    # Databases
    "postgresql": ["postgres", "psql", "pgsql", "postgre sql", "postgre"],
    "mysql": ["my sql"],
    "mongodb": ["mongo", "mongo db"],
    "redis": [],
    "sqlite": [],
    "oracle": ["oracle db", "oracle database"],
    "sql server": ["mssql", "ms sql", "microsoft sql server"],
    "cassandra": ["apache cassandra"],
    "elasticsearch": ["elastic search", "elk"],
    "dynamodb": ["dynamo db"],
    "pgvector": [],
    # Cloud / DevOps
    "aws": ["amazon web services"],
    "azure": ["microsoft azure"],
    "gcp": ["google cloud", "google cloud platform"],
    "docker": ["containerization", "docker compose", "docker-compose"],
    "kubernetes": ["k8s", "kube"],
    "terraform": [],
    "ansible": [],
    "jenkins": [],
    "ci/cd": ["cicd", "ci cd", "continuous integration", "continuous deployment"],
    "github actions": [],
    "git": ["github", "gitlab", "version control"],
    "linux": ["unix", "ubuntu", "centos", "rhel"],
    "nginx": [],
    # Data / ML / AI
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "natural language processing": ["nlp"],
    "computer vision": ["cv"],
    "generative ai": ["genai", "gen ai"],
    "large language models": ["llm", "llms"],
    "langchain": [],
    "langgraph": [],
    "tensorflow": ["tf"],
    "pytorch": ["torch"],
    "keras": [],
    "scikit-learn": ["sklearn", "scikit learn", "scikit"],
    "pandas": [],
    "numpy": [],
    "spark": ["apache spark", "pyspark"],
    "hadoop": ["apache hadoop"],
    "kafka": ["apache kafka"],
    "airflow": ["apache airflow"],
    "tableau": [],
    "power bi": ["powerbi"],
    "excel": ["ms excel", "microsoft excel"],
    "data analysis": ["data analytics"],
    "statistics": [],
    # Testing / practices
    "pytest": [],
    "junit": [],
    "selenium": [],
    "agile": ["scrum", "kanban"],
    "jira": [],
    "system design": [],
    "data structures": ["dsa", "data structures and algorithms"],
}

# Aliases that are ordinary English words or single letters. They are honoured when a
# skill is given explicitly (e.g. in a skill list) but never matched by free-text scanning.
TEXT_SCAN_DENYLIST: set[str] = {
    "c", "r", "go", "rest", "node", "spring", "shell", "ts", "tf", "dl", "cv", "ml",
    "py", "kube", "unix", "scikit", "rails", "ror", "elk", "torch", "excel", "statistics",
    "agile", "scrum", "kanban", "git", "github", "gitlab", "oracle", "swift", "express",
}


def iter_alias_rows():
    """Yield (alias, canonical_name) pairs, including canonical -> itself."""
    for canonical, aliases in SKILL_TAXONOMY.items():
        yield canonical, canonical
        for alias in aliases:
            yield alias.lower(), canonical
