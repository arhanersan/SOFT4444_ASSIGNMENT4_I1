from google import genai
from google.genai import types
from config import API_KEY, MODEL_NAME, LANGUAGE
import time

client = genai.Client(api_key=API_KEY)

class AIAgent:
    def __init__(self, role_name, persona_path, temperature=0.7, metrics=None):
        self.role_name = role_name
        self.temperature = temperature
        self.system_prompt = self._load_prompt(persona_path)
        self.metrics = metrics  # Optional performance metrics tracker

    def _load_prompt(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content.replace("{LANGUAGE}", LANGUAGE)

    def execute_task(self, user_input, history_context="", retries=3, wait=10):
        full_input = f"{user_input}\n\n[COMPANY_MEMORY]\n{history_context}" if history_context else user_input

        for attempt in range(retries):
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=full_input,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        temperature=self.temperature
                    )
                )
                
                # Track API usage if metrics available
                if self.metrics:
                    prompt_tokens = 0
                    completion_tokens = 0
                    if hasattr(response, 'usage_metadata') and response.usage_metadata:
                        prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                        completion_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)
                    self.metrics.record_api_call(self.role_name, prompt_tokens, completion_tokens)
                
                return response.text
            except Exception as e:
                if self.metrics:
                    self.metrics.record_api_error(str(e), self.role_name)
                    
                if attempt < retries - 1:
                    print(f"  API error ({attempt+1}/{retries}): Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise