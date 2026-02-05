from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
import os
from dotenv import load_dotenv

load_dotenv()

def rag_chain(embedding_path: str = "embeddings/faiss_index"):
    # Load embeddings and vector DB
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = FAISS.load_local(embedding_path, embeddings, allow_dangerous_deserialization=True)
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    # Prompt
    prompt = PromptTemplate(
        input_variables=["context", "chapter_number", "topic_name"],
        template=r"""
        Chapter: {chapter_number}  
        Topic: {topic_name}
        
        From the provided RD Sharma textbook content, extract **only the math questions**. These questions usually begin with:
        - "QUESTION", "Q.", "EXAMPLE", "ILLUSTRATION", or a number like "1."
        
        Strict instruction- extract every question from the content that contains these words in their beginning- - "Question", "Q.", "Example", "Illustration", or a number like "1."
        Give the questions in the ordered way, in the order how it is given the RD Sharma textbook content
        
        
        Stop extracting when you reach sections like:
        - "ANSWER", "SOLUTION", or "EXPLANATION"
        
        Return each question in **clean LaTeX format**:
        - Use \frac{{a}}{{b}}, \sqrt{{x}}, etc.
        - Wrap equations in \[ ... \] or $$ ... $$
        - Format vertically like:
        
        Question 1:  
        \[ x = \frac{{1}}{{2}} \]
        
        Question 2:  
        \[ P(A \cup B) = P(A) + P(B) - P(A \cap B) \]
        
        Use a new line when one question end and next question starts. means simply give a line space between questions.
        Dont just write \n give real line space between them
        Do NOT include explanation or reasoning.
        """
    )

    # Format Input Step
    def format_input(user_query: str):
        docs = retriever.invoke(user_query)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Split: chapter - topic
        if "-" in user_query:
            chapter_number, topic_name = map(str.strip, user_query.split("-", 1))
        else:
            chapter_number = "Unknown"
            topic_name = user_query.strip()

        return {
            "context": context,
            "chapter_number": chapter_number,
            "topic_name": topic_name
        }

    llm = ChatGroq(model="moonshotai/kimi-k2-instruct")

    chain = RunnableLambda(format_input) | prompt | llm
    return chain


def run_chain(user_topic: str) -> str:
    print("Extracting question using LLM model")
    chain = rag_chain()

    try:
        response = chain.invoke(user_topic)
    except Exception as e:
        print(f"❌ Exception: {e}")
        return "❌ Error: " + str(e)

    if isinstance(response, dict) and "content" in response:
        return response["content"]
    else:
        return str(response)
