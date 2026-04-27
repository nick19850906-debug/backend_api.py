# 파일명: backend_api.py
# 이 파일은 프론트엔드와 완전히 분리된 독립적인 FastAPI 기반 백엔드 서버입니다.

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from typing import List

# 1. FastAPI 애플리케이션 인스턴스 초기화 [7, 11]
app = FastAPI(
    title="AI Powered Quotation Generator API",
    description="자연어 요청을 분석하여 구조화된 견적서 데이터를 반환하는 백엔드 마이크로서비스",
    version="2.0.0"
)

# 2. CORS(Cross-Origin Resource Sharing) 미들웨어 설정 
# 웹 기반 환경(CodePen, 로컬 등)에서의 접근을 허용합니다.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 운영 환경에서는 명확한 도메인으로 제한해야 합니다.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. OpenAI 비동기 클라이언트 초기화
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    print("경고: OPENAI_API_KEY 환경 변수가 설정되지 않았습니다. API 호출 시 에러가 발생합니다.")
client = AsyncOpenAI(api_key=api_key)

# -------------------------------------------------------------------
# Pydantic 데이터 모델 정의: OpenAI Structured Outputs를 위한 강제 스키마 [15, 19]
# -------------------------------------------------------------------

class QuoteRequest(BaseModel):
    """프론트엔드에서 백엔드로 전송되는 사용자 요청 페이로드 스키마"""
    user_prompt: str = Field(..., description="견적서 생성을 위한 사용자의 자연어 입력 텍스트")

class LineItem(BaseModel):
    """견적서 내 개별 서비스 또는 제품 항목에 대한 상세 스키마 """
    description: str = Field(description="제공되는 제품, 서비스 또는 작업의 명확하고 구체적인 설명")
    quantity: float = Field(description="제공 수량 (시간, 일수, 개수 등)")
    unit_price: float = Field(description="단위당 가격 (단가)")
    line_total: float = Field(description="항목별 총액 (반드시 quantity * unit_price의 수학적 결과여야 함)")

class QuoteResponseData(BaseModel):
    """OpenAI 모델이 반환해야 하는 최종 견적서의 전체 구조 스키마 [16, 20]"""
    client_name: str = Field(description="요청에서 식별된 고객, 회사 또는 부서 이름. 불명확한 경우 '고객님'으로 표기")
    project_title: str = Field(description="전체 견적서의 목적을 명확히 나타내는 공식 프로젝트 제목")
    items: List[LineItem] = Field(description="분석된 개별 견적 항목들의 리스트")
    subtotal: float = Field(description="세금이 적용되기 전 모든 항목(line_total)의 총 합계 금액")
    tax_rate: float = Field(description="적용된 부가가치세율 (명시되지 않은 경우 한국 표준인 0.1(10%) 적용)")
    tax_amount: float = Field(description="청구될 세금 금액 (subtotal * tax_rate의 수학적 결과)")
    grand_total: float = Field(description="세금을 포함한 최종 총 결제 금액 (subtotal + tax_amount의 수학적 결과)")
    currency: str = Field(description="사용된 통화 기호 (예: 'KRW', 'USD'. 명시되지 않으면 'KRW' 적용)")

# -------------------------------------------------------------------
# 엔드포인트 구현
# -------------------------------------------------------------------

@app.post("/api/generate-quote", response_model=QuoteResponseData)
async def generate_quote_endpoint(request: QuoteRequest):
    """
    사용자의 자연어 요청을 받아 OpenAI LLM을 통해 수학적으로 검증되고
    정형화된 견적서 JSON 데이터를 생성하여 반환합니다.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="서버에 OpenAI API 키가 구성되지 않았습니다.")

    # 시스템 프롬프트: AI의 페르소나를 정의하고 명확한 추출 및 계산 규칙을 부여 [16, 20]
    system_instruction = """
    당신은 엔터프라이즈 환경에서 B2B 및 B2C 견적서를 작성하는 최고 수준의 'AI 견적 산출 에이전트'입니다.
    사용자의 텍스트에서 완벽하게 구조화된 견적 데이터를 추출하십시오.
    
    [엄격한 데이터 추출 및 계산 규칙]
    1. 사용자의 텍스트에서 서비스/제품명, 수량, 단가를 정확히 추출하십시오.
       단가나 수량이 명시되지 않은 경우, 업계 표준에 기반한 합리적인 추정치를 부여하십시오.
    2. 수학적 무결성을 철저히 보장해야 합니다. 
       - 각 항목의 `line_total`은 반드시 `quantity`와 `unit_price`의 곱이어야 합니다.
       - `subtotal`은 모든 항목의 `line_total` 합계와 정확히 일치해야 합니다.
    3. 세금 처리: 특별한 언급이 없다면 `tax_rate`는 0.1 (10%)을 적용합니다. 
       - `tax_amount`는 `subtotal * tax_rate` 여야 합니다.
    4. `grand_total`은 `subtotal + tax_amount` 의 합과 정확히 일치해야 합니다.
    5. 통화(currency)는 한국어 맥락일 경우 'KRW'를 기본으로 설정합니다.
    
    당신의 응답은 지정된 JSON 스키마를 완벽하게 준수해야 하며, 추가적인 설명 텍스트 없이 데이터만 반환해야 합니다.
    """

    try:
        # OpenAI의 최신 Structured Outputs 기능(.parse)을 사용하여 Pydantic 모델에 기반한 응답 강제 [15, 19]
        response = await client.beta.chat.completions.parse(
            model="gpt-4o-2024-08-06", # 복잡한 스키마를 100% 준수하는 최신 모델 지정 
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": request.user_prompt}
            ],
            response_format=QuoteResponseData, # 정의된 Pydantic 클래스를 응답 포맷으로 직접 전달 [15]
            temperature=0.1 # 계산의 일관성과 결과의 정확성을 극대화하기 위해 낮은 온도 설정 
        )
        
        # 모델이 생성하고 검증한 Pydantic 객체를 추출하여 반환
        extracted_data = response.choices.message.parsed
        return extracted_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 견적 생성 중 오류가 발생했습니다: {str(e)}")
