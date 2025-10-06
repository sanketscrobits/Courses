import os
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(current_dir, "db", "chroma_db")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

db = Chroma(persist_directory=persistent_directory,
            embedding_function=embeddings)

query = "Where does Gandalf meet Frodo?"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 10, "score_threshold": 0.5}, 
)
relevant_docs = retriever.invoke(query)

all_docs_content = ""
for i, doc in enumerate(relevant_docs, 1):
    all_docs_content += f"Document {i}:\n{doc.page_content}\n"
    if doc.metadata:
        all_docs_content += f"Source: {doc.metadata.get('source', 'Unknown')}\n"
    all_docs_content += "\n"

print("\n--- Relevant Documents ---")
print(all_docs_content)

messages = [
    SystemMessage(content="You are a helpful assistant which transforms these extracted data into meaningful sentences"),
    HumanMessage(content=f"Based on this query: '{query}'\n\nHere are the relevant documents:\n{all_docs_content}"),
]

result = model.invoke(messages)