import aiohttp
import os
import tiktoken

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

class AzureAPI:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.max_tokens = 4096

    def request(self, messages: list):
        if self.model_name:
            headers = {
                "api-key": os.environ.get("AZURE_API_KEY"),
                "Content-Type": "application/json",
            }
            url = f"{os.environ.get('AZURE_API_BASE_URL')}/openai/deployments/{self.model_name}/chat/completions?api-version={os.environ.get('AZURE_API_VERSION')}"
            total_tokens = self.tokenizer(messages=messages)
            if total_tokens > self.max_tokens:
                print("[Azure]: Trim messages")
                if messages[0]["role"] == "system":
                    system_message = messages.pop(0)
                for message in messages:
                    removed_message = messages.pop(0)
                    total_tokens = self.tokenizer(messages=messages)
                    print(f"Removed message: {removed_message}")
                    if total_tokens < self.max_tokens and len(messages) <= 1:
                        if system_message:
                            messages.insert(0, system_message)
                        break
            data = {
                "messages": messages,
                "temperature": 0.,
                "max_tokens": self.max_tokens,
                "stream": True
            }
            payload = data
            
            async def stream_chat():
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload, headers=headers) as response:
                        if response.status != 200:
                            # Raise error if the response status is not OK
                            error_message = await response.text()
                            raise HTTPException(status_code=response.status, detail=error_message)
                        
                        # Stream chunks of data as they arrive
                        async for chunk in response.content.iter_any():
                            yield chunk
            
            return StreamingResponse(stream_chat(), media_type="text/event-stream", headers=headers)
        else:
            raise "Set azure model name first"
    
    def tokenizer(self, messages: list) -> int:
        llm_messages = []
        for message in messages:
            if message["role"] == "assistant":
                llm_messages.append(AIMessage(content=message["content"]))
            elif message["role"] == "system":
                llm_messages.append(SystemMessage(content=message["content"]))
            elif message["role"] == "user":
                llm_messages.append(HumanMessage(content=message["content"]))
        
        total_tokens = 0
        encoding = tiktoken.get_encoding(encoding_name="cl100k_base")
        for message in llm_messages:
            total_tokens += len(encoding.encode(text=message.content))
        return total_tokens