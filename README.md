Company Policy AI — Easy Interview Study Guide
This README explains the project in simple language. Read it from top to bottom, then practise the interview questions near the end.
Important: This guide describes the code in this project. It does not claim that the project has enterprise security or that every possible interviewer question can be predicted.

1. Explain the project in 30 seconds
This is a company policy question-answering system built with Retrieval-Augmented Generation (RAG). An administrator uploads company policies. The application extracts the text, splits it into small pieces called chunks, converts each chunk into a numerical embedding using Ollama, and saves the text and embedding in SQLite. When an employee asks a question, the application embeds the question, finds relevant policy chunks, and gives those chunks to a local language model. The model writes an answer using the retrieved policy text and the application displays the sources.

The project also contains an educational vector-database demo that compares Brute Force, KD-Tree and HNSW search.
2. What problem does it solve?
Employees often have to search long documents or ask HR simple questions about leave, remote work, benefits and other company rules. This application lets them ask questions in normal language and find relevant policy passages.

The key goal is to answer from company documents rather than make up a policy. If no suitable passage is found, the policy assistant says it cannot find an applicable rule and recommends HR clarification.
3. Technologies used
Technology	What it does in this project
Python	Main programming language and application logic
Flask	Runs the web server and REST API endpoints
HTML, CSS, JavaScript	Builds the browser interface and calls the API
NumPy	Stores vectors and performs vector calculations
Ollama	Runs the embedding model and language model locally
nomic-embed-text	Converts text and questions into embedding vectors
llama3.2	Generates the natural-language answer from retrieved policy passages
SQLite	Stores policy chunks, embeddings, HR clarification tickets and audit events
PyMuPDF (fitz)	Extracts text from uploaded PDF files
The policy upload interface accepts PDF, TXT, MD and CSV files, or pasted text.
4. What is RAG?
RAG means Retrieval-Augmented Generation. It has two main jobs:
1. Retrieval: find the document passages that are most relevant to the user's question.
2. Generation: give those passages to a language model so it can write a clear answer.
Why use RAG? The language model does not need to rely only on information it learned during training. It receives relevant company policy text at question time. This makes answers more connected to the company's documents and allows the source passages to be shown.

RAG does not guarantee that every answer is correct. The quality depends on the uploaded documents, text extraction, chunking, embeddings, retrieval and the model's response. A human should review important HR decisions.
5. How the policy assistant works
A. Uploading a policy
1. An administrator opens Manage Policies.
2. They enter a document title, department, location, employment type, version and optional effective date.
3. They upload a PDF/TXT/MD/CSV file or paste the policy text.
4. The application extracts the text. PDF text extraction uses PyMuPDF.
5. The text is split into chunks of about 220 words, with an overlap of 35 words.
6. Ollama's nomic-embed-text model converts each chunk into a vector (a list of numbers representing its meaning).
7. SQLite stores each chunk, its embedding, document details and employee-scope fields.
Why chunks? A whole policy may be too large or broad to send for every question. Smaller passages make it easier to retrieve the relevant section. The overlap helps avoid losing context at chunk boundaries.
B. Asking a question
1. An employee selects their department, location and employment type, then enters a question.
2. The application converts the question into an embedding using the same embedding model.
3. It checks active policy chunks and filters them by employee scope. A policy marked All (or company-wide) can apply to everyone; otherwise the selected scope must match.
4. It calculates cosine distance between the question vector and each eligible chunk vector.
5. The closest matching passages are selected. The code requests up to 20 at most; the UI normally asks for 6. Passages with cosine distance greater than 0.78 are excluded.
6. The selected passages, employee context and question are added to a prompt for llama3.2.
7. The model generates an answer. The API returns the answer and source details such as policy title, version, chunk ID and excerpt.
Remember: cosine distance is a distance measure here; a smaller value means the vectors are more similar.
C. If no policy passage is found
The application returns a message saying it could not find an applicable passage, does not guess, and recommends contacting HR or creating a clarification ticket.
D. What-if questions
The what-if mode asks the model to evaluate a hypothetical situation against the retrieved policy passages. It is intended to distinguish confirmed rules, conditional outcomes and missing information. It does not approve an employee's request.
6. Other policy features
- Policy version comparison: compares the latest two uploaded versions with the same title using Python's difflib text diff. It highlights text additions and removals; it does not interpret legal meaning.
- Potential policy overlaps: compares embeddings from active chunks in different documents. Similar passages are flagged for human review. Similarity does not prove that two rules contradict each other.
- HR clarification tickets: saves a question, category, summary, employee department/location, status and creation time in SQLite. This is a local ticket list, not a connection to a real HR ticketing platform.
- Analytics: shows counts of active documents, chunks, questions and tickets, plus recent audit activity.
- Health endpoint: reports whether Ollama is reachable and which model names are configured.
7. The vector database demo
The original home page (/) is a separate educational demonstration of vector search. It includes three search algorithms:
Algorithm	Simple explanation	Search behaviour in this project
Brute Force	Calculates the distance from the query to every vector, then sorts the results.	Exact baseline; approximately O(N × d) work for N vectors of dimension d.
KD-Tree	Organises vectors by splitting the space along dimensions.	Can search efficiently in suitable low-dimensional data; performance can degrade in high dimensions.
HNSW	Builds a graph with multiple layers, with fewer nodes in upper layers. Search starts high and moves toward closer candidates.	Approximate nearest-neighbour search, often useful for larger vector collections.
The demo also supports three distance metrics:
- Cosine distance: compares vector direction; useful when the direction of an embedding matters more than its magnitude.
- Euclidean distance: straight-line distance between two vectors.
- Manhattan distance: sum of absolute differences across dimensions.
The demo's preloaded sample vectors are 16-dimensional. The real text embeddings come from Ollama and their dimension is determined by the embedding model output. Do not confuse the 16-dimensional demo vectors with the policy text embeddings.
8. Project files
File	Purpose
main.py	Flask server, vector algorithms, Ollama client, document handling, policy RAG logic and API routes
index.html	Original vector database visualizer UI
policy.html	Company policy dashboard UI: ask, upload, insights and tickets
requirements.txt	Python package dependencies
README.md	Project setup and study guide
policy_data.sqlite3	Created when the app runs; stores policy data, tickets and audit events
9. How to run the project
Requirements
- Python 3.9 or newer
- Ollama installed and running
- The two Ollama models downloaded
Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2
python main.py
If PowerShell blocks activation, run this in that PowerShell window and activate again:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
macOS / Linux
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2
python main.py
If Ollama is not already running, start it in another terminal with ollama serve.

Open these pages:
- Vector database demo: http://localhost:8080/
- Company policy assistant: http://localhost:8080/policy
10. Main API endpoints
Method	Endpoint	Purpose
GET	/policy	Serves the policy dashboard
POST	/policy/upload	Uploads and indexes a policy
GET	/policy/documents	Lists policy documents and versions
POST	/policy/ask	Retrieves policy passages and generates an answer
POST	/policy/compare	Compares versions of a policy title
GET	/policy/conflicts	Finds potentially overlapping policy passages
POST	/policy/tickets	Creates an HR clarification ticket
GET	/policy/tickets	Lists saved tickets
GET	/policy/analytics	Returns dashboard counts and recent activity
GET	/policy/health	Checks app/Ollama health details
There are also original vector-demo endpoints such as /search, /insert, /delete/<id>, /items, /benchmark and /hnsw-info.
11. Interview questions and simple answers
Q1. What is your project?
It is a company policy assistant using RAG. It indexes company policy documents, retrieves relevant passages for an employee's question, and uses a local language model to generate an answer with source information.
Q2. Why did you build it?
To reduce the effort of searching long policy documents and help employees find policy information using normal language. It can also direct employees to HR when the uploaded policies do not contain an answer.
Q3. What is an embedding?
An embedding is a list of numbers that represents the meaning of text. Texts with similar meanings tend to have vectors that are close in the embedding space.
Q4. Why do you need an embedding model and an LLM?
They have different jobs. nomic-embed-text converts text into vectors for searching. llama3.2 reads the retrieved passages and writes the answer.
Q5. What is chunking and why is overlap used?
Chunking splits a long document into smaller text pieces. Overlap repeats some words between neighbouring chunks so context near a boundary is less likely to be lost. This project uses approximately 220 words per policy chunk and 35 words of overlap.
Q6. How do you retrieve the right policy?
The app embeds the question, filters active policy chunks by department/location/employment type, calculates cosine distance, sorts by distance and selects the closest chunks under the configured distance threshold.
Q7. What is cosine distance?
It measures how different two vector directions are. In this implementation, a lower cosine distance indicates a closer semantic match.
Q8. What happens after retrieval?
The retrieved passages and employee context are placed into a carefully worded prompt. Ollama runs llama3.2, and the generated answer is returned with source metadata.
Q9. How do you reduce hallucinations?
The prompt instructs the model to answer only from the supplied policy excerpts, not invent missing rules, identify conflicts and recommend HR clarification when evidence is missing. If retrieval finds no applicable passage, the backend returns a fixed no-evidence response instead of asking the LLM to guess. This reduces risk but cannot eliminate hallucinations completely.
Q10. What is the difference between RAG and fine-tuning?
RAG retrieves external information and supplies it to the model at question time. Fine-tuning changes model behaviour by training it further. This project uses RAG; it does not fine-tune the language model.
Q11. Why Ollama?
Ollama provides a local way to run the embedding and generation models and exposes an HTTP API that this Python application calls. It avoids depending on a hosted LLM API for this prototype.
Q12. Why Flask?
Flask is a lightweight Python web framework. It serves the HTML pages and exposes endpoints that the JavaScript frontend calls.
Q13. Why SQLite?
SQLite is simple to set up and stores the policy chunks, their embeddings as JSON text, employee scope, versions, tickets and audit events in a local database file. It suits a prototype; a larger multi-user deployment may need a managed database and vector index.
Q14. Why are there three vector search algorithms?
They demonstrate different trade-offs. Brute Force is simple and exact, KD-Tree partitions the vector space, and HNSW uses a layered graph for approximate nearest-neighbour search. The demo lets users compare their search times and results.
Q15. Is HNSW exact?
No. HNSW is an approximate nearest-neighbour method. It aims to find very close results efficiently, but it may not always return the exact same neighbours as exhaustive Brute Force search.
Q16. What does version comparison do?
It uses difflib.unified_diff to show text changes between the two most recently uploaded versions grouped under a title. It is a text comparison, not an automatic policy interpretation.
Q17. Does the conflict detector prove that policies conflict?
No. It finds semantically similar passages from different active documents and flags them as candidates for review. Similarity does not prove contradiction; HR must review them.
Q18. How does employee context work?
The question request includes department, location and employment type. The retrieval step only considers active chunks whose scope matches those values or is marked All/company-wide. In this prototype, these are user-provided filters, not verified identity attributes or a security boundary.
Q19. What if the answer is not in the policy?
The application should say it cannot find an applicable policy passage and recommend HR clarification. An employee can create a local clarification ticket.
Q20. What are the limitations?
This is a prototype. It does not include employee login, role-based access control, verified employee profiles, encryption-at-rest controls, retention/deletion workflows, production monitoring, or integration with a real HR ticketing system. The ticket list is local. The overlap detector is only a review aid. Policy answers need human validation for important decisions.
Q21. How would you improve it for production?
I would add authentication and role-based authorization, verified employee attributes, secure document permissions, encryption and key management, audit/retention controls, backups, monitoring, tests, policy approval workflows, a production database/vector store, and integration with the company's HR ticketing platform. I would also evaluate retrieval quality with a test set and have HR review answer accuracy.
Q22. How would you test answer quality?
Create a set of approved policy questions with expected answers and source passages. Test questions that are directly answered, questions with no answer, department-specific questions, old/new versions and deliberately conflicting documents. Measure whether the correct passage is retrieved and whether the generated answer stays within that evidence. Have HR subject-matter experts review results.
12. A good way to explain the architecture at the interview
Draw this flow on paper or a whiteboard:
ADMIN UPLOADS POLICY
        |
        v
Extract text from file
        |
        v
Split text into overlapping chunks
        |
        v
Ollama embedding model
        |
        v
Save chunk + vector + scope + version in SQLite

EMPLOYEE ASKS QUESTION
        |
        v
Embed the question
        |
        v
Filter policies by employee context
        |
        v
Cosine-distance retrieval of relevant chunks
        |
        v
Send question + retrieved chunks to llama3.2
        |
        v
Answer + source passages shown in web UI
When explaining, be clear about the distinction between retrieval (finding evidence) and generation (writing the response). That is the central idea of this project.
13. What to be honest about in the interview
- The policy RAG path stores data in SQLite and calculates cosine distances over the eligible policy chunks in Python. It is not currently using the HNSW index for policy retrieval.
- HNSW, KD-Tree and Brute Force are implemented in the separate vector database demo. The original document demo also has an HNSW/brute-force search path.
- The policy UI's employee department/location/employment type are filters supplied by the user. They are not authenticated permissions.
- The policy tickets are stored locally; they are not sent to HR software.
- Similarity-based overlap detection is not a definitive contradiction detector.
- This project was syntax-checked, but a full live run depends on installing its packages and running Ollama with the required models. Test it on your machine before claiming a successful end-to-end deployment.
14. Final interview practice tip
For almost any technical question, answer in this order:
1. What it is: define the component in one sentence.
2. Why it is used: explain the problem it solves.
3. How this project uses it: name the relevant file/function/step.
4. Trade-off or limitation: show that you understand what it cannot do.
Do not pretend to know something you have not implemented. A clear explanation of what the project does, what you personally understand, and what you would improve is stronger than claiming it can do everything.