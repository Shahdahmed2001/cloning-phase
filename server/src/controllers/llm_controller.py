from models.interfaces import BaseLLMConfigurationInterface
from helpers import get_config
from models.enums import LLMProvider,LLMExecutionMode
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_cohere import ChatCohere
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage, AIMessage, SystemMessage


class LLMController(BaseLLMConfigurationInterface):
    def __init__(self,params: Dict[str, Any]={"max_tokens":get_config().MAX_TOKENS,"temperature":get_config().TEMPERATURE},system_message:str=None):
        BaseLLMConfigurationInterface.__init__(self, params)
        self.config=get_config()
        self.SYSTEM_MESSAGE=SystemMessage(content=system_message.strip())

    def setup(self) -> bool:
        """
        setup Model (local or remote)
        Returns: True if success
        """
        # ======================== 
        # REMOTE SETUP :
        # ========================
        if self.config.LLM_MODE==LLMExecutionMode.REMOTE.value:
            self.mode=LLMExecutionMode.REMOTE.value
            
            # ======================== 
            # 1) GEMINI SETUP  :
            # ========================
            if self.config.LLM_PROVIDER==LLMProvider.GEMINI.value:
                
                self.api_key=self.config.GEMINI_API_KEY
                self.model_id=self.config.GEMINI_MODEL_ID
                self.base_url=None
                
                self.client=ChatGoogleGenerativeAI(
                    model=self.model_id,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    api_key=self.api_key
                    )
                self._is_connected=True
                
            # ======================== 
            # 2) OPENAI SETUP :
            # ========================
            elif self.config.LLM_PROVIDER==LLMProvider.OPENAI.value:
                
                self.api_key=self.config.OPENAI_API_KEY
                self.model_id=self.config.OPENAI_MODEL_ID
                self.base_url=self.config.OPEN_AI_BASE_URL
                
                self.client=ChatOpenAI(
                    model=self.model_id,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    api_key=self.api_key,
                    base_url=self.base_url
                    )
                self._is_connected=True
            # ========================
            # 3) CLAUDE SETUP :
            # ========================
            elif self.config.LLM_PROVIDER==LLMProvider.CLAUDE.value:
                self.api_key=self.config.CLAUDE_API_KEY
                self.model_id=self.config.CLAUDE_MODEL_ID
                self.base_url=None
                
                self.client=ChatAnthropic(
                    model=self.model_id,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    api_key=self.api_key,
                    )
                self._is_connected=True
            # ========================
            # 4) COHERE SETUP :
            # ========================
            elif self.config.LLM_PROVIDER==LLMProvider.COHERE.value:
                self.api_key=self.config.COHERE_API_KEY
                self.model_id=self.config.COHERE_MODEL_ID
                
                self.client=ChatCohere(
                    model=self.model_id,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    cohere_api_key=self.api_key,
                    )
                self._is_connected=True
            
            # ========================
            # UNKNOWN PROVIDER :
            # ========================
            else:
                self._is_connected=False
                raise ValueError(f"Unknown provider: {self.config.LLM_PROVIDER}")
         
        # ======================== 
        # LOCAL SETUP :
        # ========================   
        elif self.config.LLM_MODE==LLMExecutionMode.LOCAL.value:
            self.mode=LLMExecutionMode.LOCAL.value

            self.api_key=self.config.OLLAMA_API_KEY
            self.model_id=self.config.OLLAMA_MODEL_ID
            self.base_url=self.config.OLLAMA_BASE_URL
            
            self.client=ChatOllama(
                model=self.model_id,
                base_url=self.base_url,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.api_key,
                )
            self._is_connected=True        
        
        # ========================
        # UNKNOWN MODE :
        # ========================
        else:
            self._is_connected=False
            raise ValueError(f"Unknown execution mode: {self.config.LLM_MODE}")   

        return self._is_connected
    
    def update_system_message(self,text:str):
        """
        Create system message for LLM
        Args:
            text: system prompt text
        Update: SystemMessage object
        """
        self.SYSTEM_MESSAGE=SystemMessage(content=text.strip())
        
    def release_history(self):
        """
        Release conversation history
        """
        self.history = []
        
    def generate_response(self, user_input: str) -> str:
        """
        Core generation method
        Args:
            user_input: current user message
        Returns: Generated text
        """
        if not self._is_connected:
            raise ConnectionError("LLM Client is not connected. Please run setup() first.")
        if self.SYSTEM_MESSAGE is None:
            raise ValueError("System message is not initialized. Please run update_system_message() first.")
        if not user_input.strip():
            raise ValueError("User input is empty.")
        if len(self.history)==0 or not self.history:
            self.history=[]
            self.history.append(self.SYSTEM_MESSAGE)
        if self.SYSTEM_MESSAGE not in self.history:
            self.history.insert(0,self.SYSTEM_MESSAGE)  
        human_message= HumanMessage(content=user_input.strip())
        self.history.append(human_message)
        response = self.client.invoke(self.history)
        self.history.append(AIMessage(content=response.content))
        
        return response.content
    
    def cleanup(self):
        """
        Release resources
        """
        self.client = None
        self.history = []
        self._is_connected = False
        self.SYSTEM_MESSAGE = None

