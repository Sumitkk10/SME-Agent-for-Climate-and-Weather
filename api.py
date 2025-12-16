"""
FastAPI Server for K-12 Climate & Weather SME Agent

This module provides a REST API interface for the Climate SME Agent system.
It exposes endpoints for querying, curriculum generation, and tool usage.

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload  # for development
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Add src to path
sys.path.append(str(Path(__file__).parent))

from climate_sme_agent import ClimateSMEAgent
from src.tools import EmailTool

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global agent instance
agent_instance: Optional[ClimateSMEAgent] = None
conversation_sessions: Dict[str, ClimateSMEAgent] = {}


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    question: str = Field(..., description="The question to ask")
    difficulty_level: str = Field(
        default="intermediate",
        description="Difficulty level: basic, intermediate, or advanced"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID for conversation continuity"
    )


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    answer: str = Field(..., description="The agent's response")
    difficulty_level: str = Field(..., description="Difficulty level used")
    session_id: Optional[str] = Field(None, description="Session ID for this conversation")


class CurriculumRequest(BaseModel):
    """Request model for curriculum generation."""
    topics: List[str] = Field(..., description="List of topics to cover")
    grade_band: str = Field(
        default="K6-8",
        description="Grade band: K1-5, K6-8, K9-10, or K11-12"
    )
    weeks: Optional[int] = Field(
        default=None,
        description="Number of weeks/lessons (defaults to number of topics)"
    )
    export_format: str = Field(
        default="pdf",
        description="Export format: pdf, docx, or pptx"
    )
    output_path: Optional[str] = Field(
        default="curriculum_plan",
        description="Output filename (extension optional)"
    )


class CurriculumResponse(BaseModel):
    """Response model for curriculum generation."""
    success: bool = Field(..., description="Whether generation was successful")
    file_path: Optional[str] = Field(None, description="Path to generated file")
    message: str = Field(..., description="Status message")


class ToolExecuteRequest(BaseModel):
    """Request model for tool execution."""
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Tool parameters as key-value pairs"
    )


class ToolExecuteResponse(BaseModel):
    """Response model for tool execution."""
    success: bool = Field(..., description="Whether execution was successful")
    result: Optional[Any] = Field(None, description="Tool execution result")
    error: Optional[str] = Field(None, description="Error message if failed")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    vector_store_loaded: bool = Field(..., description="Whether vector store is loaded")
    llm_available: bool = Field(..., description="Whether LLM is available")
    tools_available: int = Field(..., description="Number of tools available")


class ConversationResetRequest(BaseModel):
    """Request model for conversation reset."""
    session_id: str = Field(..., description="Session ID to reset")


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global agent_instance
    
    # Startup
    logger.info("Starting FastAPI server...")
    logger.info("Initializing Climate SME Agent...")
    
    try:
        # Get configuration from environment variables
        vector_store_path = os.getenv("VECTOR_STORE_PATH", "./vector_store")
        llm_provider = os.getenv("LLM_PROVIDER", "ollama")
        llm_model = os.getenv("LLM_MODEL", "llama3.2")
        enable_tools = os.getenv("ENABLE_TOOLS", "true").lower() == "true"
        enable_memory = os.getenv("ENABLE_MEMORY", "true").lower() == "true"
        
        agent_instance = ClimateSMEAgent(
            vector_store_path=vector_store_path,
            llm_provider=llm_provider,
            llm_model=llm_model,
            enable_tools=enable_tools,
            enable_memory=enable_memory
        )
        
        # Update email tool with chat history provider for API sessions
        if hasattr(agent_instance, 'tool_registry'):
            email_tool = agent_instance.tool_registry.get_tool('email')
            if email_tool:
                def get_chat_history(session_id: str) -> Optional[str]:
                    """Get chat history from API conversation sessions."""
                    if session_id in conversation_sessions:
                        agent = conversation_sessions[session_id]
                        if hasattr(agent, 'agent') and hasattr(agent.agent, 'conversation_state'):
                            state = agent.agent.conversation_state
                            return state.format_history(include_metadata=False)
                    return None
                
                email_tool.chat_history_provider = get_chat_history
        
        logger.info("✓ Climate SME Agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        logger.error("Server will start but agent endpoints may not work")
        agent_instance = None
    
    yield
    
    # Shutdown
    logger.info("Shutting down FastAPI server...")
    agent_instance = None
    conversation_sessions.clear()


# Create FastAPI app
app = FastAPI(
    title="K-12 Climate & Weather SME Agent API",
    description="REST API for the K-12 Climate & Weather Subject Matter Expert Agent",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency to get agent instance
def get_agent() -> ClimateSMEAgent:
    """Get the global agent instance."""
    if agent_instance is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Please check server logs."
        )
    return agent_instance


def get_session_agent(session_id: Optional[str] = None) -> ClimateSMEAgent:
    """Get agent instance for a session (or create one)."""
    if session_id:
        if session_id not in conversation_sessions:
            # Create a new agent instance for this session
            vector_store_path = os.getenv("VECTOR_STORE_PATH", "./vector_store")
            llm_provider = os.getenv("LLM_PROVIDER", "ollama")
            llm_model = os.getenv("LLM_MODEL", "llama3.2")
            enable_tools = os.getenv("ENABLE_TOOLS", "true").lower() == "true"
            enable_memory = os.getenv("ENABLE_MEMORY", "true").lower() == "true"
            
            try:
                conversation_sessions[session_id] = ClimateSMEAgent(
                    vector_store_path=vector_store_path,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    enable_tools=enable_tools,
                    enable_memory=enable_memory
                )
            except Exception as e:
                logger.error(f"Failed to create session agent: {e}")
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to create session agent: {str(e)}"
                )
        return conversation_sessions[session_id]
    else:
        return get_agent()


# API Endpoints

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "K-12 Climate & Weather SME Agent API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "query": "/query",
            "chat": "/chat",
            "curriculum": "/curriculum",
            "tools": "/tools",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check(agent: ClimateSMEAgent = Depends(get_agent)):
    """Health check endpoint."""
    try:
        vector_store_loaded = hasattr(agent, 'vector_store') and agent.vector_store is not None
        llm_available = hasattr(agent, 'llm') and agent.llm is not None
        tools_available = len(agent.tool_registry.tools) if hasattr(agent, 'tool_registry') else 0
        
        status = "healthy" if (vector_store_loaded and llm_available) else "degraded"
        
        return HealthResponse(
            status=status,
            vector_store_loaded=vector_store_loaded,
            llm_available=llm_available,
            tools_available=tools_available
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            vector_store_loaded=False,
            llm_available=False,
            tools_available=0
        )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(
    request: QueryRequest,
    agent: ClimateSMEAgent = Depends(get_agent)
):
    """
    Ask a single question to the agent.
    
    This endpoint processes a single query without maintaining conversation history.
    For conversational queries with memory, use the /chat endpoint.
    """
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        if request.difficulty_level not in ["basic", "intermediate", "advanced"]:
            raise HTTPException(
                status_code=400,
                detail="difficulty_level must be one of: basic, intermediate, advanced"
            )
        
        logger.info(f"Processing query: {request.question[:100]}...")
        
        answer = agent.query(
            question=request.question,
            difficulty_level=request.difficulty_level,
            verbose=False
        )
        
        return QueryResponse(
            answer=answer,
            difficulty_level=request.difficulty_level,
            session_id=request.session_id
        )
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")


@app.get("/query", response_model=QueryResponse, tags=["Query"])
async def query_get(
    question: str,
    difficulty_level: str = "intermediate",
    session_id: Optional[str] = None,
    agent: ClimateSMEAgent = Depends(get_agent)
):
    """
    Ask a single question to the agent (GET endpoint for browser access).
    
    Usage in browser: 
    http://localhost:8000/query?question=What%20is%20climate%20change?&difficulty_level=basic
    
    This endpoint processes a single query without maintaining conversation history.
    For conversational queries with memory, use the /chat endpoint.
    """
    try:
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        if difficulty_level not in ["basic", "intermediate", "advanced"]:
            raise HTTPException(
                status_code=400,
                detail="difficulty_level must be one of: basic, intermediate, advanced"
            )
        
        logger.info(f"Processing query (GET): {question[:100]}...")
        
        answer = agent.query(
            question=question,
            difficulty_level=difficulty_level,
            verbose=False
        )
        
        return QueryResponse(
            answer=answer,
            difficulty_level=difficulty_level,
            session_id=session_id
        )
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")


@app.post("/chat", response_model=QueryResponse, tags=["Query"])
async def chat(
    request: QueryRequest,
    session_id: Optional[str] = None
):
    """
    Chat with the agent with conversation memory.
    
    This endpoint maintains conversation history for a session.
    Provide a session_id to maintain context across multiple requests.
    """
    try:
        # Use session_id from request or query parameter
        session_id = request.session_id or session_id or "default"
        
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        if request.difficulty_level not in ["basic", "intermediate", "advanced"]:
            raise HTTPException(
                status_code=400,
                detail="difficulty_level must be one of: basic, intermediate, advanced"
            )
        
        # Get or create session agent
        agent = get_session_agent(session_id)
        
        logger.info(f"Processing chat query (session: {session_id}): {request.question[:100]}...")
        
        answer = agent.agent.chat(
            request.question,
            difficulty_level=request.difficulty_level
        )
        
        return QueryResponse(
            answer=answer,
            difficulty_level=request.difficulty_level,
            session_id=session_id
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process chat: {str(e)}")


@app.get("/chat", response_model=QueryResponse, tags=["Query"])
async def chat_get(
    question: str,
    difficulty_level: str = "intermediate",
    session_id: Optional[str] = None
):
    """
    Chat with the agent with conversation memory (GET endpoint for browser access).
    
    Usage in browser:
    http://localhost:8000/chat?question=What%20causes%20hurricanes?&difficulty_level=intermediate&session_id=my-session
    
    This endpoint maintains conversation history for a session.
    Provide a session_id to maintain context across multiple requests.
    """
    try:
        # Use session_id from query parameter or default
        session_id = session_id or "default"
        
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        if difficulty_level not in ["basic", "intermediate", "advanced"]:
            raise HTTPException(
                status_code=400,
                detail="difficulty_level must be one of: basic, intermediate, advanced"
            )
        
        # Get or create session agent
        agent = get_session_agent(session_id)
        
        logger.info(f"Processing chat query (GET, session: {session_id}): {question[:100]}...")
        
        answer = agent.agent.chat(
            question,
            difficulty_level=difficulty_level
        )
        
        return QueryResponse(
            answer=answer,
            difficulty_level=difficulty_level,
            session_id=session_id
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process chat: {str(e)}")


@app.post("/curriculum", response_model=CurriculumResponse, tags=["Curriculum"])
async def generate_curriculum(
    request: CurriculumRequest,
    agent: ClimateSMEAgent = Depends(get_agent)
):
    """
    Generate a curriculum plan for specified topics.
    
    Creates a curriculum plan covering the provided topics for the specified grade band
    and exports it in the requested format (PDF, DOCX, or PPTX).
    """
    try:
        if not request.topics or len(request.topics) == 0:
            raise HTTPException(status_code=400, detail="At least one topic is required")
        
        if request.grade_band not in ["K1-5", "K6-8", "K9-10", "K11-12"]:
            raise HTTPException(
                status_code=400,
                detail="grade_band must be one of: K1-5, K6-8, K9-10, K11-12"
            )
        
        if request.export_format not in ["pdf", "docx", "pptx"]:
            raise HTTPException(
                status_code=400,
                detail="export_format must be one of: pdf, docx, pptx"
            )
        
        logger.info(f"Generating curriculum for topics: {request.topics}")
        
        file_path = agent.generate_curriculum_plan(
            topics=request.topics,
            grade_band=request.grade_band,
            weeks=request.weeks,
            export_format=request.export_format,
            output_path=request.output_path or "curriculum_plan"
        )
        
        return CurriculumResponse(
            success=True,
            file_path=file_path,
            message=f"Curriculum plan generated successfully: {file_path}"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Curriculum generation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate curriculum: {str(e)}"
        )


@app.get("/tools", tags=["Tools"])
async def list_tools(agent: ClimateSMEAgent = Depends(get_agent)):
    """List all available tools."""
    try:
        if not hasattr(agent, 'tool_registry') or not agent.enable_tools:
            return {
                "tools": [],
                "message": "Tools are not enabled"
            }
        
        tools = agent.tool_registry.list_tools()
        return {
            "tools": tools,
            "count": len(tools)
        }
    except Exception as e:
        logger.error(f"Failed to list tools: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list tools: {str(e)}")


@app.post("/tools/{tool_name}", response_model=ToolExecuteResponse, tags=["Tools"])
async def execute_tool(
    tool_name: str,
    request: ToolExecuteRequest,
    agent: ClimateSMEAgent = Depends(get_agent)
):
    """
    Execute a tool by name.
    
    Available tools can be listed using the /tools endpoint.
    The tool_name in the URL path takes precedence over the one in the request body.
    """
    try:
        if not hasattr(agent, 'tool_registry') or not agent.enable_tools:
            raise HTTPException(status_code=503, detail="Tools are not enabled")
        
        # Use tool_name from path (takes precedence)
        tool_name_to_use = tool_name
        
        logger.info(f"Executing tool: {tool_name_to_use} with parameters: {request.parameters}")
        
        result = agent.tool_registry.execute_tool(tool_name_to_use, **request.parameters)
        
        if result.success:
            return ToolExecuteResponse(
                success=True,
                result=result.result,
                error=None
            )
        else:
            return ToolExecuteResponse(
                success=False,
                result=None,
                error=result.error
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Tool execution failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to execute tool: {str(e)}"
        )


@app.post("/conversation/reset", tags=["Conversation"])
async def reset_conversation(request: ConversationResetRequest):
    """
    Reset conversation history for a session.
    
    This clears the conversation memory for the specified session.
    """
    try:
        if request.session_id in conversation_sessions:
            agent = conversation_sessions[request.session_id]
            agent.agent.reset_conversation()
            return {
                "success": True,
                "message": f"Conversation reset for session: {request.session_id}"
            }
        else:
            return {
                "success": True,
                "message": f"Session {request.session_id} not found (may not exist yet)"
            }
    except Exception as e:
        logger.error(f"Failed to reset conversation: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to reset conversation: {str(e)}"
        )


@app.delete("/conversation/{session_id}", tags=["Conversation"])
async def delete_session(session_id: str):
    """
    Delete a conversation session.
    
    This removes the session and frees associated resources.
    """
    try:
        if session_id in conversation_sessions:
            del conversation_sessions[session_id]
            return {
                "success": True,
                "message": f"Session {session_id} deleted"
            }
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Session {session_id} not found"
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete session: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete session: {str(e)}"
        )


@app.get("/conversation/{session_id}/history", tags=["Conversation"])
async def get_conversation_history(session_id: str):
    """
    Get conversation history for a session.
    
    Returns the formatted chat history that can be used for email or reports.
    """
    try:
        if session_id not in conversation_sessions:
            raise HTTPException(
                status_code=404,
                detail=f"Session {session_id} not found"
            )
        
        agent = conversation_sessions[session_id]
        if hasattr(agent, 'agent') and hasattr(agent.agent, 'conversation_state'):
            state = agent.agent.conversation_state
            history = state.format_history(include_metadata=False)
            
            return {
                "session_id": session_id,
                "history": history,
                "turn_count": len(state.turns)
            }
        else:
            return {
                "session_id": session_id,
                "history": "",
                "turn_count": 0
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get conversation history: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get conversation history: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    import os
    
    # Allow port to be configured via environment variable
    port = int(os.getenv("API_PORT", "8000"))
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=port,
        reload=True
    )

