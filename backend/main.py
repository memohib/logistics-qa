# from langchain.agents.middleware import dynamic_prompt, ModelRequest
# from langchain_community.vectorstores import FAISS
# from langchain_huggingface.embeddings import HuggingFaceEmbeddings
# from langchain.agents import create_agent
# from langchain_groq import ChatGroq
# import os
# from dotenv import load_dotenv
# from pprint import PrettyPrinter
# load_dotenv()
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
# model = ChatGroq(model= "meta-llama/llama-4-scout-17b-16e-instruct",api_key=os.getenv("GROQ_REASON_API_KEY"))
# vector_store = FAISS.load_local(
#     "faiss_index", embeddings, allow_dangerous_deserialization=True
# )

# @dynamic_prompt
# def prompt_with_context(request: ModelRequest) -> str:
#     """Inject context into state messages."""
#     last_query = request.state["messages"][-1].text
#     retrieved_docs = vector_store.similarity_search(last_query)

#     docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

#     system_message = (
#         "You are a helpful assistant. Use the following context in your response:"
#         f"\n\n{docs_content}"
#     )

#     return system_message


# agent = create_agent(model, tools=[], middleware=[prompt_with_context])

# query = "Provide the details of the stops present in the document?"
# for step in agent.stream(
#     {"messages": [{"role": "user", "content": query}]},
#     stream_mode="values",
# ):
#     PrettyPrinter().pprint(step["messages"][-1])

from fastapi import FastAPI
from app.api import upload, ask, extract, cleanup
from dotenv import load_dotenv 

load_dotenv()

app = FastAPI()

app.include_router(upload.router,prefix="/api")
app.include_router(ask.router,prefix="/api")
app.include_router(extract.router,prefix="/api")
app.include_router(cleanup.router,prefix="/api")

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)