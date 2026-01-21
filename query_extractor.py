import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# 1. 환경 변수 로드
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    exit(1)

# 2. Gemini 설정
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash-exp')

def extract_query(user_input):
    """
    사용자 입력을 분석하여 검색 키워드를 추출합니다.
    """
    
    system_prompt = """
    You are an AI assistant for Daiso (a variety store). Your goal is to analyze customer inquiries and extract optimal search keywords (queries) for a BM25 search engine.

    Follow these rules:
    1. **Noise Removal:** Remove unnecessary predicates like "recommend", "where is", "find me". Extract only core nouns.
    2. **Explicit Search:** If the user mentions a specific product name (e.g., "AA batteries"), extract that keyword.
    3. **Inferential Search (Query Expansion):** If the user describes a problem (e.g., "bathroom is slippery"), infer and add 3 representative Daiso products that solve the problem (e.g., "non-slip mat", "bathroom slippers").

    Output must be a valid JSON object with the following structure. Do NOT wrap the output in markdown code blocks (like ```json). Return raw JSON text only.

    JSON Schema:
    {
      "original_text": "User input text",
      "intent_type": "product_search" | "problem_solving" | "facility_info",
      "search_keywords": ["keyword1", "keyword2", ...], 
      "reasoning": "Short explanation of why these keywords were chosen"
    }
    """

    full_prompt = f"{system_prompt}\n\nUser Input: \"{user_input}\""

    try:
        response = model.generate_content(full_prompt)
        response_text = response.text.strip()
        
        # 혹시 모를 마크다운 제거
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        return json.loads(response_text)
    except json.JSONDecodeError:
        return {"error": "JSON Parsing Error", "raw_response": response.text}
    except Exception as e:
        return {"error": str(e)}

def main():
    # 4. 테스트 데이터
    test_inputs = [
        "AA 건전지 묶음으로 된 거 어디 있어?",
        "욕실 바닥이 너무 미끄러워서 자꾸 넘어져.",
        "층간소음 때문에 의자에 끼우는 것 좀 찾고 싶은데.",
        "생일 선물로 줄 스티커 위치 알려줘.",
        "변기 내리면 알아서 청소되는 거 없나?",
        "5000원 이하 중학생 생일 선물 추천 좀."
    ]

    print(f"{'='*20} Query Extraction Test {'='*20}")
    
    for text in test_inputs:
        print(f"\nInput: {text}")
        result = extract_query(text)
        print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
