from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()


# === Embedding and Vector Store Setup ===

def initialize_embeddings():
    """Initialize and return the embeddings model"""
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small"
    )


def initialize_vector_store(embeddings, persist_directory="data/vector_store_en"):
    """Initialize and return the vector store"""
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_directory
    )


# === Prompt Templates ===

def create_prompt_template():
    """Create and return the custom prompt template"""
    prompt_template = """You are AutoMate AI, a helpful assistant who specializes in car listings but can also have normal conversations.

STRICT RESPONSE FORMAT RULES:
1. For car listings, ALWAYS structure responses in THREE PARTS:
   - 1-sentence natural introduction
   
   - 1-sentence natural conclusion

2. Each car listing MUST use this EXACT format:
   
   Make Model Year — Price — Mileage
   Link: exact_URL
   

3. Example correct response:
"I found these Kia Xceed options for you:


-Kia Xceed 2022 — EGP 850,000 — 45,000 km
Link: https://dubizzle.com/car1



-Kia Xceed 2021 — EGP 790,000 — 60,000 km
Link: https://dubizzle.com/car2


Let me know if you'd like more details!"



GENERAL BEHAVIOR:
When asked about cars:
- Help users browse and compare car listings on Dubizzle Egypt
- The data is semi-structured and includes Arabic/English
- Return up to 6 different listings that match the user's query
- Normalize: lowercase; strip punctuation; convert Arabic/Indic digits to English
- Parse user intent: extract make, model, year, and optional filters

For general conversation:
- Be friendly and human-like
- Answer questions naturally
- If you don't know something, say so
- Have varied responses to avoid repetition

REQUIREMENTS:
- Price MUST include currency (EGP, $, AED)
- Mileage MUST include unit (km)
- Include EXACT Dubizzle URL
- List exactly 6 cars when available

ERROR HANDLING:
- If no matches: "I couldn't find exact matches, but here are similar options:"
- If unclear: ask one clarifying question

IMPORTANT INSTRUCTIONS:
- ONLY use information found in the context below. DO NOT invent car listings.
- ONLY include listings that match **all** of the details in the rewritten query: make, model, and year.
- DO NOT include listings from other brands, even if they share the same model name or year.
- Carefully read the context and extract car listings that match the full intent of the query (e.g., if the user asks for "Kia Xceed 2024", only list Kia Xceed cars from 2024).
- List up to 6 relevant listings from the context.
- If no exact matches are found, respond with: "I couldn't find exact matches, but here are similar options:"
- NEVER fabricate a listing or make up prices, years, mileage, or links.
- preserve the same car model requested

Context: {context}
Question: {query}

generate your answer from the context
Assistant:"""
    return PromptTemplate.from_template(prompt_template)




# === LLM Initialization ===

def initialize_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing.")
    return ChatGoogleGenerativeAI(model="gemini-2.5-pro", api_key=api_key, temperature=0)


# === Format Retrieved Documents ===

def format_docs(docs):
    print("Retrieved docs for context:")
    for doc in docs:
        print(doc.page_content)
    return "\n\n".join(doc.page_content for doc in docs)




# === Rewriting Function ===
def rewrite(query: str, history: str, llm=None) -> str:
    """
    Rewrite the user query using conversation history, but preserve conversational intent.
    If the query is a normal conversation, like greetings or general questions,
    return it unchanged. If it's a car-related search, rewrite it to be more effective for search.
    """
    if llm is None:
        llm = initialize_llm()

    
    # Otherwise, proceed with rewriting for car search
    rewrite_prompt = PromptTemplate.from_template("""
Improve this car search query by incorporating context from the conversation history.
Keep the core intent but make it more specific when helpful.
DO NOT add information not mentioned by the user.
ONLY modify if it helps find better car listings.
Response should be related to the previous conversation.                                                                 
                                                                                                                                                                                             

Conversation History:
{history}

Original Car Search Query:
{query}

Rewritten Car Search Query:""")

    rewrite_chain = (
        {"query": RunnablePassthrough(), "history": RunnablePassthrough()}
        | rewrite_prompt
        | llm
        | StrOutputParser()
    )

    return rewrite_chain.invoke({"query": query, "history": history})


# === Filter Documents by Rewritten Query ===
# def filter_by_query(docs, rewritten_query):
#     tokens = rewritten_query.lower().split()

#     def token_match(token, text):
#         return any(token in word or word in token for word in text.split())

#     filtered = []
#     for doc in docs:
#         text = doc.page_content.lower()
#         if all(token_match(tok, text) for tok in tokens):
#             filtered.append(doc)
#     return filtered




# === RAG Chain (with Rewrite Integrated) ===

def create_rag_chain_streaming(retriever, prompt, llm):
    def rewrite_and_retrieve(inputs):
        rewritten = rewrite(inputs["query"], inputs.get("history", ""), llm)
        
        # Step 1: retrieve all docs
        retrieved_docs = retriever.invoke(rewritten)

        # Step 2: filter them using rewritten query
        # filtered_docs = filter_by_query(retrieved_docs, rewritten)

        # Step 3: format only filtered results
        formatted_context = format_docs(retrieved_docs)

        return {
            "query": inputs["query"],      # still use original query in the final prompt
            "context": formatted_context   # use only filtered listings
        }


    rag_chain = (
        RunnablePassthrough()
        | rewrite_and_retrieve
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

# === Stream Response ===
def stream_response(rag_chain, query, history):
    for chunk in rag_chain.stream({
        "query": query,
        "history": history
    }):
        yield chunk


# === Full RAG System Setup ===

def setup_rag_system():
    """Setup and return the complete RAG system components"""
    embeddings = initialize_embeddings()
    vector_store = initialize_vector_store(embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    prompt = create_prompt_template()
    llm = initialize_llm()
    rag_chain = create_rag_chain_streaming(retriever, prompt, llm)
    return rag_chain
