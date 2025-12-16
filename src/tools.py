"""
Step H: Tool-Using Capabilities

This module defines tools that the agent can use to enhance its capabilities:
- Knowledge retrieval tool (search vector store)
- Calculator tool (for climate calculations)
- Source lookup tool (get document details)
- Definition tool (get domain-specific definitions)

Tools follow a standardized interface for easy integration.
"""

import logging
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import re
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ToolType(Enum):
    """Types of tools available."""
    RETRIEVAL = "retrieval"
    CALCULATOR = "calculator"
    SOURCE_LOOKUP = "source_lookup"
    DEFINITION = "definition"
    EMAIL = "email"


@dataclass
class ToolSchema:
    """Schema definition for a tool."""
    
    name: str
    type: ToolType
    description: str
    parameters: Dict[str, Any]
    required_params: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'name': self.name,
            'type': self.type.value,
            'description': self.description,
            'parameters': self.parameters,
            'required_params': self.required_params
        }


@dataclass
class ToolResult:
    """Result from tool execution."""
    
    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseTool:
    """Base class for all tools."""
    
    def __init__(self, name: str, description: str):
        """
        Initialize tool.
        
        Args:
            name: Tool name
            description: Tool description
        """
        self.name = name
        self.description = description
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        raise NotImplementedError
    
    def execute(self, **kwargs) -> ToolResult:
        """Execute tool with parameters."""
        raise NotImplementedError


class RetrievalTool(BaseTool):
    """
    Tool for retrieving information from the vector store.
    """
    
    def __init__(self, retriever):
        """
        Initialize retrieval tool.
        
        Args:
            retriever: HierarchicalRetriever instance
        """
        super().__init__(
            name="knowledge_retrieval",
            description="Search the climate and weather knowledge base for relevant information"
        )
        self.retriever = retriever
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        return ToolSchema(
            name=self.name,
            type=ToolType.RETRIEVAL,
            description=self.description,
            parameters={
                'query': {
                    'type': 'string',
                    'description': 'Search query to find relevant information'
                },
                'top_k': {
                    'type': 'integer',
                    'description': 'Number of results to return (default: 5)',
                    'default': 5
                },
                'difficulty_level': {
                    'type': 'string',
                    'description': 'Target difficulty level (K6-8, K9-10, K11-12)',
                    'default': 'K9-10'
                }
            },
            required_params=['query']
        )
    
    def execute(self, query: str, top_k: int = 5, **kwargs) -> ToolResult:
        """
        Execute retrieval.
        
        Args:
            query: Search query
            top_k: Number of results
            **kwargs: Additional parameters
            
        Returns:
            ToolResult with retrieved chunks
        """
        try:
            logger.info(f"Retrieval tool: {query}")
            
            results = self.retriever.retrieve(
                query=query,
                top_k=top_k,
                chunk_type='grandchild',
                include_parent_context=True
            )
            
            # Format results
            formatted_results = []
            for i, chunk in enumerate(results, 1):
                formatted_results.append({
                    'rank': i,
                    'text': chunk.get('text', ''),
                    'score': chunk.get('score', 0.0),
                    'source': chunk.get('metadata', {}).get('source', 'Unknown'),
                    'difficulty': chunk.get('metadata', {}).get('difficulty', 'N/A')
                })
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=formatted_results,
                metadata={'num_results': len(formatted_results)}
            )
            
        except Exception as e:
            logger.error(f"Retrieval tool error: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e)
            )


class CalculatorTool(BaseTool):
    """
    Tool for performing climate-related calculations.
    Supports temperature conversions, unit conversions, and basic math.
    """
    
    def __init__(self):
        """Initialize calculator tool."""
        super().__init__(
            name="calculator",
            description="Perform climate-related calculations and unit conversions"
        )
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        return ToolSchema(
            name=self.name,
            type=ToolType.CALCULATOR,
            description=self.description,
            parameters={
                'expression': {
                    'type': 'string',
                    'description': 'Mathematical expression or conversion to perform'
                },
                'operation': {
                    'type': 'string',
                    'description': 'Type of calculation: math, temp_conversion, unit_conversion',
                    'default': 'math'
                }
            },
            required_params=['expression']
        )
    
    def execute(self, expression: str, operation: str = 'math', **kwargs) -> ToolResult:
        """
        Execute calculation.
        
        Args:
            expression: Mathematical expression or conversion
            operation: Type of operation
            **kwargs: Additional parameters
            
        Returns:
            ToolResult with calculation result
        """
        try:
            logger.info(f"Calculator tool: {operation} - {expression}")
            
            if operation == 'temp_conversion':
                result = self._temperature_conversion(expression)
            elif operation == 'unit_conversion':
                result = self._unit_conversion(expression)
            else:
                result = self._evaluate_math(expression)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=result,
                metadata={'operation': operation}
            )
            
        except Exception as e:
            logger.error(f"Calculator tool error: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e)
            )
    
    def _temperature_conversion(self, expression: str) -> Dict[str, Any]:
        """Convert temperature between scales."""
        # Parse expression like "32F to C" or "0C to F"
        pattern = r'(-?\d+\.?\d*)\s*([CF])\s*to\s*([CF])'
        match = re.search(pattern, expression, re.IGNORECASE)
        
        if not match:
            raise ValueError("Invalid temperature format. Use: '32F to C' or '0C to F'")
        
        value = float(match.group(1))
        from_unit = match.group(2).upper()
        to_unit = match.group(3).upper()
        
        if from_unit == to_unit:
            result = value
        elif from_unit == 'F' and to_unit == 'C':
            result = (value - 32) * 5/9
        elif from_unit == 'C' and to_unit == 'F':
            result = (value * 9/5) + 32
        else:
            raise ValueError(f"Unsupported conversion: {from_unit} to {to_unit}")
        
        return {
            'original': f"{value}°{from_unit}",
            'converted': f"{result:.2f}°{to_unit}",
            'value': round(result, 2)
        }
    
    def _unit_conversion(self, expression: str) -> Dict[str, Any]:
        """Convert units (e.g., mm to inches, km/h to mph)."""
        # Parse expression like "25mm to inches" or "100km to miles"
        pattern = r'(-?\d+\.?\d*)\s*(\w+)\s*to\s*(\w+)'
        match = re.search(pattern, expression, re.IGNORECASE)
        
        if not match:
            raise ValueError("Invalid unit format. Use: '25mm to inches'")
        
        value = float(match.group(1))
        from_unit = match.group(2).lower()
        to_unit = match.group(3).lower()
        
        # Conversion factors
        conversions = {
            ('mm', 'inches'): 0.0393701,
            ('inches', 'mm'): 25.4,
            ('km', 'miles'): 0.621371,
            ('miles', 'km'): 1.60934,
            ('m', 'feet'): 3.28084,
            ('feet', 'm'): 0.3048,
            ('kph', 'mph'): 0.621371,
            ('mph', 'kph'): 1.60934,
        }
        
        key = (from_unit, to_unit)
        if key in conversions:
            result = value * conversions[key]
        else:
            raise ValueError(f"Unsupported conversion: {from_unit} to {to_unit}")
        
        return {
            'original': f"{value} {from_unit}",
            'converted': f"{result:.2f} {to_unit}",
            'value': round(result, 2)
        }
    
    def _evaluate_math(self, expression: str) -> Dict[str, Any]:
        """Evaluate mathematical expression safely."""
        # Remove any potentially dangerous characters
        safe_expr = re.sub(r'[^0-9+\-*/().\s]', '', expression)
        
        if not safe_expr:
            raise ValueError("Invalid mathematical expression")
        
        try:
            result = eval(safe_expr)
            return {
                'expression': expression,
                'result': round(result, 4),
                'value': round(result, 4)
            }
        except Exception as e:
            raise ValueError(f"Cannot evaluate expression: {e}")


class SourceLookupTool(BaseTool):
    """
    Tool for looking up source document details.
    """
    
    def __init__(self, metadata: Dict[str, Any]):
        """
        Initialize source lookup tool.
        
        Args:
            metadata: Document metadata dictionary
        """
        super().__init__(
            name="source_lookup",
            description="Look up details about source documents in the knowledge base"
        )
        self.metadata = metadata
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        return ToolSchema(
            name=self.name,
            type=ToolType.SOURCE_LOOKUP,
            description=self.description,
            parameters={
                'source_name': {
                    'type': 'string',
                    'description': 'Name or partial name of the source document'
                }
            },
            required_params=['source_name']
        )
    
    def execute(self, source_name: str, **kwargs) -> ToolResult:
        """
        Look up source details.
        
        Args:
            source_name: Source name to search for
            **kwargs: Additional parameters
            
        Returns:
            ToolResult with source details
        """
        try:
            logger.info(f"Source lookup tool: {source_name}")
            
            # Search for matching sources
            matches = []
            source_lower = source_name.lower()
            
            for file_path, meta in self.metadata.items():
                source = meta.get('source', '')
                if source_lower in source.lower():
                    matches.append({
                        'file_path': file_path,
                        'source': source,
                        'subject': meta.get('subject', 'N/A'),
                        'difficulty': meta.get('difficulty', 'N/A'),
                        'filetype': meta.get('filetype', 'N/A'),
                        'url': meta.get('url', 'N/A')
                    })
            
            if not matches:
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result=[],
                    metadata={'message': f"No sources found matching '{source_name}'"}
                )
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=matches,
                metadata={'num_matches': len(matches)}
            )
            
        except Exception as e:
            logger.error(f"Source lookup tool error: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e)
            )


class DefinitionTool(BaseTool):
    """
    Tool for looking up definitions of climate/weather terms.
    Uses retrieval focused on definition-style content.
    """
    
    def __init__(self, retriever):
        """
        Initialize definition tool.
        
        Args:
            retriever: HierarchicalRetriever instance
        """
        super().__init__(
            name="definition",
            description="Get definitions of climate and weather terms"
        )
        self.retriever = retriever
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        return ToolSchema(
            name=self.name,
            type=ToolType.DEFINITION,
            description=self.description,
            parameters={
                'term': {
                    'type': 'string',
                    'description': 'Climate or weather term to define'
                }
            },
            required_params=['term']
        )
    
    def execute(self, term: str, **kwargs) -> ToolResult:
        """
        Get definition of term.
        
        Args:
            term: Term to define
            **kwargs: Additional parameters
            
        Returns:
            ToolResult with definition
        """
        try:
            logger.info(f"Definition tool: {term}")
            
            # Create definition-focused query
            query = f"What is {term}? Define {term}."
            
            # Retrieve
            results = self.retriever.retrieve(
                query=query,
                top_k=3,
                chunk_type='grandchild'
            )
            
            if not results:
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result=None,
                    metadata={'message': f"No definition found for '{term}'"}
                )
            
            # Extract best definition
            best_match = results[0]
            definition = best_match.get('text', '').strip()
            source = best_match.get('metadata', {}).get('source', 'Unknown')
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result={
                    'term': term,
                    'definition': definition,
                    'source': source,
                    'confidence': best_match.get('score', 0.0)
                },
                metadata={'num_sources_checked': len(results)}
            )
            
        except Exception as e:
            logger.error(f"Definition tool error: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e)
            )


class EmailTool(BaseTool):
    """
    Tool for sending emails with reports, instructions, or chat history.
    Supports sending curriculum plans, reports, and conversation summaries.
    """
    
    def __init__(self, smtp_config: Optional[Dict[str, Any]] = None, chat_history_provider: Optional[Callable] = None):
        """
        Initialize email tool.
        
        Args:
            smtp_config: SMTP configuration dictionary with keys:
                - smtp_server: SMTP server address (default: from env or 'smtp.gmail.com')
                - smtp_port: SMTP port (default: from env or 587)
                - smtp_username: Email username (default: from env)
                - smtp_password: Email password/app password (default: from env)
                - from_email: Sender email address (default: from env or smtp_username)
            chat_history_provider: Optional callable that takes session_id and returns chat history string
        """
        super().__init__(
            name="email",
            description="Send emails with reports, curriculum plans, instructions, or chat history to specified recipients"
        )
        
        # Load SMTP configuration from environment or provided config
        self.smtp_config = smtp_config or {}
        self.smtp_server = self.smtp_config.get('smtp_server') or os.getenv('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = int(self.smtp_config.get('smtp_port') or os.getenv('SMTP_PORT', '587'))
        self.smtp_username = self.smtp_config.get('smtp_username') or os.getenv('SMTP_USERNAME', '')
        self.smtp_password = self.smtp_config.get('smtp_password') or os.getenv('SMTP_PASSWORD', '')
        self.from_email = self.smtp_config.get('from_email') or os.getenv('FROM_EMAIL', self.smtp_username)
        
        # Chat history provider function
        self.chat_history_provider = chat_history_provider
        
        # Check if email is configured
        self.email_configured = bool(self.smtp_username and self.smtp_password)
        
        if not self.email_configured:
            logger.warning("Email tool initialized but SMTP credentials not configured. Set SMTP_USERNAME and SMTP_PASSWORD environment variables.")
    
    def get_schema(self) -> ToolSchema:
        """Get tool schema."""
        return ToolSchema(
            name=self.name,
            type=ToolType.EMAIL,
            description=self.description,
            parameters={
                'to_email': {
                    'type': 'string',
                    'description': 'Recipient email address (required)'
                },
                'subject': {
                    'type': 'string',
                    'description': 'Email subject line'
                },
                'body': {
                    'type': 'string',
                    'description': 'Email body text (can include chat history, instructions, or summaries)'
                },
                'attachment_path': {
                    'type': 'string',
                    'description': 'Path to file to attach (e.g., curriculum PDF, report)'
                },
                'attachment_name': {
                    'type': 'string',
                    'description': 'Custom name for attachment (optional, defaults to filename)'
                },
                'send_chat_history': {
                    'type': 'boolean',
                    'description': 'Include chat history in email body (requires session_id)',
                    'default': False
                },
                'session_id': {
                    'type': 'string',
                    'description': 'Session ID to retrieve chat history from (if send_chat_history is True)'
                }
            },
            required_params=['to_email']
        )
    
    def execute(
        self,
        to_email: str,
        subject: str = "Climate & Weather SME Agent - Report",
        body: str = "",
        attachment_path: Optional[str] = None,
        attachment_name: Optional[str] = None,
        send_chat_history: bool = False,
        session_id: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Send email with optional attachment and chat history.
        
        Args:
            to_email: Recipient email address
            subject: Email subject
            body: Email body text
            attachment_path: Path to file to attach
            attachment_name: Custom attachment name
            send_chat_history: Whether to include chat history
            session_id: Session ID for chat history retrieval
            **kwargs: Additional parameters
            
        Returns:
            ToolResult with email sending status
        """
        try:
            if not self.email_configured:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error="Email not configured. Please set SMTP_USERNAME and SMTP_PASSWORD environment variables."
                )
            
            # Validate email address
            if not self._is_valid_email(to_email):
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error=f"Invalid email address: {to_email}"
                )
            
            logger.info(f"Email tool: Sending email to {to_email}")
            
            # Create email message
            msg = MIMEMultipart()
            msg['From'] = self.from_email
            msg['To'] = to_email
            msg['Subject'] = subject
            
            # Build email body
            email_body = body
            
            # Add chat history if requested
            if send_chat_history and session_id:
                chat_history = self._get_chat_history(session_id)
                if chat_history:
                    email_body += "\n\n--- Chat History ---\n" + chat_history
            
            msg.attach(MIMEText(email_body, 'plain'))
            
            # Add attachment if provided
            if attachment_path:
                attachment_result = self._add_attachment(msg, attachment_path, attachment_name)
                if not attachment_result['success']:
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        result=None,
                        error=f"Failed to attach file: {attachment_result['error']}"
                    )
            
            # Send email
            try:
                server = smtplib.SMTP(self.smtp_server, self.smtp_port)
                server.starttls()
                server.login(self.smtp_username, self.smtp_password)
                text = msg.as_string()
                server.sendmail(self.from_email, to_email, text)
                server.quit()
                
                logger.info(f"Email sent successfully to {to_email}")
                
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result={
                        'to': to_email,
                        'subject': subject,
                        'sent': True,
                        'has_attachment': bool(attachment_path),
                        'has_chat_history': send_chat_history
                    },
                    metadata={
                        'attachment_path': attachment_path,
                        'session_id': session_id
                    }
                )
            except smtplib.SMTPAuthenticationError:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error="SMTP authentication failed. Check your email credentials."
                )
            except smtplib.SMTPException as e:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error=f"SMTP error: {str(e)}"
                )
            
        except Exception as e:
            logger.error(f"Email tool error: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(e)
            )
    
    def _is_valid_email(self, email: str) -> bool:
        """Validate email address format."""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))
    
    def _add_attachment(self, msg: MIMEMultipart, file_path: str, custom_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Add file attachment to email.
        
        Args:
            msg: MIMEMultipart message
            file_path: Path to file
            custom_name: Custom attachment name
            
        Returns:
            Dict with success status and error if any
        """
        try:
            file_path_obj = Path(file_path)
            if not file_path_obj.exists():
                return {'success': False, 'error': f'File not found: {file_path}'}
            
            with open(file_path, 'rb') as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())
            
            encoders.encode_base64(part)
            
            attachment_name = custom_name or file_path_obj.name
            part.add_header(
                'Content-Disposition',
                f'attachment; filename= {attachment_name}'
            )
            
            msg.attach(part)
            return {'success': True}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _get_chat_history(self, session_id: str) -> Optional[str]:
        """
        Get chat history for a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            Formatted chat history string or None
        """
        if self.chat_history_provider:
            try:
                return self.chat_history_provider(session_id)
            except Exception as e:
                logger.error(f"Failed to retrieve chat history: {e}")
                return None
        
        # Fallback: try to access conversation_sessions if available
        # This is a workaround for when the tool is used outside the API context
        try:
            # Try to import and access conversation_sessions from api module
            import sys
            if 'api' in sys.modules:
                api_module = sys.modules['api']
                if hasattr(api_module, 'conversation_sessions'):
                    sessions = api_module.conversation_sessions
                    if session_id in sessions:
                        agent = sessions[session_id]
                        if hasattr(agent, 'agent') and hasattr(agent.agent, 'conversation_state'):
                            state = agent.agent.conversation_state
                            return state.format_history(include_metadata=False)
        except Exception as e:
            logger.debug(f"Could not access chat history: {e}")
        
        logger.warning(f"Chat history not available for session {session_id}. Pass chat history in body parameter.")
        return None


class ToolRegistry:
    """
    Registry for managing available tools.
    """
    
    def __init__(self):
        """Initialize tool registry."""
        self.tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool):
        """
        Register a tool.
        
        Args:
            tool: Tool to register
        """
        self.tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Get tool by name."""
        return self.tools.get(name)
    
    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools."""
        return [tool.get_schema().to_dict() for tool in self.tools.values()]
    
    def execute_tool(self, name: str, **kwargs) -> ToolResult:
        """
        Execute a tool by name.
        
        Args:
            name: Tool name
            **kwargs: Tool parameters
            
        Returns:
            ToolResult
        """
        tool = self.get_tool(name)
        if not tool:
            return ToolResult(
                tool_name=name,
                success=False,
                result=None,
                error=f"Tool '{name}' not found"
            )
        
        return tool.execute(**kwargs)


# Demo and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Testing Tool System (Step H)")
    print("=" * 80)
    
    # Test Calculator Tool
    print("\n1. Testing Calculator Tool:")
    print("-" * 40)
    
    calc = CalculatorTool()
    
    # Temperature conversion
    result = calc.execute("32F to C", operation="temp_conversion")
    if result.success:
        print(f"✓ Temperature: {result.result}")
    
    # Unit conversion
    result = calc.execute("100km to miles", operation="unit_conversion")
    if result.success:
        print(f"✓ Distance: {result.result}")
    
    # Math
    result = calc.execute("(25 + 15) * 2", operation="math")
    if result.success:
        print(f"✓ Math: {result.result}")
    
    # Test Tool Registry
    print("\n\n2. Testing Tool Registry:")
    print("-" * 40)
    
    registry = ToolRegistry()
    registry.register(calc)
    
    tools = registry.list_tools()
    print(f"Registered tools: {len(tools)}")
    for tool in tools:
        print(f"  - {tool['name']}: {tool['description']}")
    
    # Execute through registry
    result = registry.execute_tool("calculator", expression="0C to F", operation="temp_conversion")
    if result.success:
        print(f"\n✓ Registry execution: {result.result}")
    
    print("\n" + "=" * 80)
    print("Tool System Ready!")
    print("Available: Retrieval, Calculator, Source Lookup, Definition")
    print("=" * 80)
