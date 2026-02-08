from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI

load_dotenv()
client = OpenAI()

#1. from existing embedding
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)
vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning-rag",
    embedding=embedding_model
)

# 2. take input from the user
user_query = input('Ask something: ')

# 3. find relavant chunks from existing vector db
search_results = vector_db.similarity_search(query=user_query)


# 4. designing the context
context = "\n\n\n".join([f"Page Content: {result.page_content}\n Page Number: {result.metadata['page_label']}\n File Location: {result.metadata['source']}"for result in search_results])

# 5. preparing system prompt

SYSTEM_PROMPT= f"""
You are a helpfull AI assistant who answer user query base on the available context retrieved from a PDF file along with page_contents and page number

You should only answer the user based on the following context and navigate user to open the right page number to know more 

Context:{context}
"""

response = client.chat.completions.create(
    model='gpt-4o-mini',
    messages=[
        {
            "role":"system",
            "content": SYSTEM_PROMPT
        },
        {
            "role":"user",
            "content":user_query
        }
    ]
)

print(response.choices[0].message.content)