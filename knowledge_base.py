import chromadb

# Persistent client: the data is saved in the my_chroma_db folder and survives restarts
client = chromadb.PersistentClient(path="./my_chroma_db")

collection = client.get_or_create_collection(
    name="my_knowledge",
    configuration={"hnsw": {"space": "cosine"}},
)

# (text, module, topic)
notes = [
    # Module 3: Databases & SQL
    ("SQL SELECT with WHERE pulls only the rows that match a condition.", "3", "database"),
    ("A JOIN combines rows from two tables using a shared column like a user id.", "3", "database"),
    ("A primary key uniquely identifies each row, and a foreign key points to a row in another table.", "3", "database"),
    # Module 4: REST APIs
    ("The requests library sends HTTP calls like GET and POST from Python.", "4", "api"),
    ("Status code 404 means not found, 201 means created, and 500 means the server had an error.", "4", "api"),
    ("Always check the response status before calling .json() on an API response.", "4", "api"),
    # Module 5: FastAPI
    ("FastAPI validates incoming request data using Pydantic models and returns 422 when it is invalid.", "5", "api"),
    ("Passwords are hashed with bcrypt before they are stored in the database.", "5", "security"),
    ("JWT tokens let a user stay logged in without the server keeping a session.", "5", "security"),
    ("pytest with TestClient sends fake requests to the API without starting a real server.", "5", "testing"),
    # Module 6: Web & Streamlit
    ("CSS Flexbox lines up elements in a row and controls the spacing between them.", "6", "frontend"),
    ("JavaScript fetch() calls an API from the browser and must check response.ok.", "6", "frontend"),
    ("Streamlit re-runs the whole script on every click, so st.session_state is used to keep values.", "6", "frontend"),
    ("st.columns, st.tabs, and the sidebar organize the layout of a Streamlit dashboard.", "6", "frontend"),
    # Module 7: Embeddings
    ("Embeddings turn text into vectors of numbers so similar meanings end up close together.", "7", "ai"),
    ("Long documents are split into chunks with some overlap before they are embedded.", "7", "ai"),
    ("ChromaDB stores embeddings in collections and returns distances where lower means more similar.", "7", "ai"),
]

# upsert instead of add, so running the script again doesn't fail on existing IDs
collection.upsert(
    ids=[f"note_{i}" for i in range(len(notes))],
    documents=[text for text, module, topic in notes],
    metadatas=[{"module": module, "topic": topic} for text, module, topic in notes],
)

print(f"Collection '{collection.name}' has {collection.count()} documents.")


def search(query, module=None, n_results=5):
    """Returns the top matches as (distance, text, metadata). Optionally limit to one module."""
    if module:
        results = collection.query(query_texts=[query], n_results=n_results, where={"module": module})
    else:
        results = collection.query(query_texts=[query], n_results=n_results)

    matches = []
    for i in range(len(results["documents"][0])):
        matches.append((
            results["distances"][0][i],
            results["documents"][0][i],
            results["metadatas"][0][i],
        ))
    return matches


def show(query, module=None):
    label = f" (Module {module} only)" if module else ""
    print(f'\nQuery: "{query}"{label}')
    for rank, (distance, text, meta) in enumerate(search(query, module), start=1):
        print(f"  {rank}. [distance: {distance:.4f}] (Module {meta['module']}, {meta['topic']})")
        print(f"     {text}")


# 1. Broad query, no filter
show("How do I protect user accounts?")

# 2. Same kind of question, limited to Module 6
show("How do I talk to a backend?", module="6")

# 3. Query using completely different words than the stored notes
show("my app forgets everything whenever someone presses a button")
