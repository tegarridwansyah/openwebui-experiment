import aiohttp
import base64
import json
import os
import tiktoken

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from dotenv import load_dotenv
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
load_dotenv()

class AmazonAPI:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.max_tokens = 4096

    def request(self, messages: list):
        print(f"MASUK AMAZON API: {self.model_name}")
        if self.model_name:
            url = f"https://{os.environ.get('SERVICE_NAME')}.{os.environ.get('REGION_NAME')}.amazonaws.com/model/{self.model_name}/invoke-with-response-stream"
            headers = {
                "Content-Type": "application/json",
            }
            total_tokens = self.tokenizer(messages=messages)
            if total_tokens > self.max_tokens:
                print("[Amazon]: Trim messages")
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
            
            # check role in messages
            for message in messages:
                if message["role"] == "system":
                    message["role"] = "assistant"
            if messages[0]["role"] == "assistant" and self.model_name == os.environ.get("WEAK_AMAZON_MODEL"):
                messages.pop(0)
            data = {
                "system": "You are Claude, an AI assistant created by Anthropic to be helpful, harmless, and honest. Your goal is to provide informative and substantive responses to queries while avoiding potential harms.",
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.max_tokens,
                "messages": messages
            }
            credentials = Credentials(os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY"))
            request = AWSRequest(
                method="POST",
                url=url,
                headers=headers,
                data=json.dumps(data),
            )
            SigV4Auth(credentials, "bedrock", os.environ.get("REGION_NAME")).add_auth(request)

            async def stream_chat():
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=data, headers=dict(request.headers)) as response:
                        if response.status != 200:
                            # Raise error if the response status is not OK
                            error_message = await response.text()
                            raise HTTPException(status_code=response.status, detail=error_message)
                        # Stream chunks of data as they arrive
                        response_str = ""
                        async for chunk in response.content.iter_any():
                            chunk_str = chunk.decode('utf-8', errors='ignore')
                            if '{"bytes":' in chunk_str:
                                # Extract Base64 JSON from `bytes` field
                                start = chunk_str.find('{"bytes":"') + len('{"bytes":"')
                                end = chunk_str.find('","p":', start)
                                if end > start:
                                    base64_content = chunk_str[start:end]

                                    # Decode Base64
                                    decoded_json = base64.b64decode(base64_content).decode('utf-8')
                                    parsed_json = json.loads(decoded_json)
                                    if parsed_json["type"] == "message_start":
                                        amazon_id = parsed_json["message"]["id"]
                                    try:
                                        response_str = (
                                            f'data: {{"choices": [{{"content_filter_results": '
                                            f'{{"hate": {{"filtered": false, "severity": "safe"}}, '
                                            f'"self_harm": {{"filtered": false, "severity": "safe"}}, '
                                            f'"sexual": {{"filtered": false, "severity": "safe"}}, '
                                            f'"violence": {{"filtered": false, "severity": "safe"}}}}, '
                                            f'"delta": {{"content": "{parsed_json["delta"]["text"]}"}}, '
                                            f'"finish_reason": null, "index": 0, "logprobs": null}}], '
                                            f'"created": 1734921211, "id": "{amazon_id}", '
                                            f'"model": "{self.model_name}", "object": "chat.completion.chunk", '
                                            f'"system_fingerprint": "fp_65792305e4"}}\n\n'
                                        )
                                        # print(f"Response_str: {response_str}")
                                        yield response_str.encode()
                                    except:
                                        continue
            
            return StreamingResponse(stream_chat(), media_type="text/event-stream")
        else:
            raise "Set amazon model name first."
    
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
