import logging
logging.basicConfig(level=logging.INFO)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from app.agents.graph import app_graph

load_dotenv()

app = FastAPI(title="Delaware SEC Agent API", version="1.0")

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # Initialize state with the user's message
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "current_user_input": request.message,
            "context": "",
            "response": ""
        }

        # Run the LangGraph workflow
        final_state = app_graph.invoke(initial_state)

        # Extract the final AI response
        ai_message = final_state["messages"][-1].content

        return ChatResponse(response=ai_message)

    except Exception as e:
        # Final layer of graceful degradation
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "architecture": "Hybrid RAG + Agentic (LlamaIndex + LangGraph)"}
