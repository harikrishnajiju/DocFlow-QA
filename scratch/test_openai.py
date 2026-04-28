import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def test_openai():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "say hello"}]
        )
        print(f"OpenAI Success: {response.choices[0].message.content}")
    except Exception as e:
        print(f"OpenAI Failed: {e}")

if __name__ == "__main__":
    test_openai()
