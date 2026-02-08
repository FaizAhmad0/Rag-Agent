from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv

load_dotenv()


# 1. load the file
pdf_path = Path(__file__).parent/"nodejs.pdf"
loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()
# print(docs[3])

# 2. chunk the file 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=400
)

chunks = text_splitter.split_documents(documents=docs)
# print(chunks[3])

# 3. Vector embedding generation
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

# 4. storing chunks in vector db
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url="http://localhost:6333",
    collection_name="learning-rag"
)
print('indexing the document is done')
