"""
FormulaLens v2.0 - 기계공학 공식 AI 해설 서비스
기능: 풀이깊이 선택 / 변수설명 / 히스토리 / 단원분류 / 오답분석 / 시험대비
"""

from flask import Flask, render_template, request, jsonify
from openai import OpenAI
import json, os, sys, pathlib
from dotenv import load_dotenv

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

_BASE = pathlib.Path(__file__).parent
load_dotenv(_BASE / ".env", override=True)  # 로컬 개발용, Vercel에서는 무시됨

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# ─── 단위 변환 ────────────────────────────────────────────────
UNIT_TABLE = {
    ("kPa","Pa"): lambda v: v*1000,    ("Pa","kPa"): lambda v: v/1000,
    ("MPa","Pa"): lambda v: v*1e6,     ("Pa","MPa"): lambda v: v/1e6,
    ("bar","Pa"): lambda v: v*1e5,     ("Pa","bar"): lambda v: v/1e5,
    ("kPa","bar"):lambda v: v/100,     ("bar","kPa"):lambda v: v*100,
    ("rpm","rad/s"):lambda v: v*2*3.14159265/60,
    ("rad/s","rpm"):lambda v: v*60/(2*3.14159265),
    ("°C","K"):  lambda v: v+273.15,   ("K","°C"):  lambda v: v-273.15,
    ("°F","°C"): lambda v: (v-32)*5/9, ("°C","°F"): lambda v: v*9/5+32,
    ("cm","m"):  lambda v: v/100,      ("m","cm"):  lambda v: v*100,
    ("mm","m"):  lambda v: v/1000,     ("m","mm"):  lambda v: v*1000,
    ("km","m"):  lambda v: v*1000,     ("m","km"):  lambda v: v/1000,
    ("N","kN"):  lambda v: v/1000,     ("kN","N"):  lambda v: v*1000,
    ("J","kJ"):  lambda v: v/1000,     ("kJ","J"):  lambda v: v*1000,
}

def convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    key = (from_unit, to_unit)
    return round(UNIT_TABLE[key](value), 6) if key in UNIT_TABLE else value

TOOLS = [{
    "type": "function",
    "function": {
        "name": "convert_unit",
        "description": "단위를 변환합니다. 문제에서 단위 불일치가 감지되면 호출하세요.",
        "parameters": {
            "type": "object",
            "properties": {
                "value":     {"type": "number", "description": "변환할 수치"},
                "from_unit": {"type": "string", "description": "현재 단위"},
                "to_unit":   {"type": "string", "description": "목표 단위"}
            },
            "required": ["value", "from_unit", "to_unit"],
            "additionalProperties": False
        }
    }
}]

# ─── Structured Output 스키마 (깊이별 분리) ──────────────────

# 깊이 1: 공식명·수식·관련개념만
RF_HINT = {
    "type": "json_schema",
    "json_schema": {
        "name": "formula_hint",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "문제_요약": {"type": "string"},
                "단원":     {"type": "string"},
                "필요한_공식": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "공식명":    {"type": "string"},
                            "수식":      {"type": "string"},
                            "관련_개념": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["공식명","수식","관련_개념"],
                        "additionalProperties": False
                    }
                },
                "풀이_순서": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["문제_요약","단원","필요한_공식","풀이_순서"],
            "additionalProperties": False
        }
    }
}

# 깊이 2·3 + 오답분석: 전체 필드
RF_FULL = {
    "type": "json_schema",
    "json_schema": {
        "name": "formula_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "문제_요약": {"type": "string"},
                "단원":     {"type": "string"},
                "필요한_공식": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "공식명":           {"type": "string"},
                            "수식":             {"type": "string"},
                            "개념_설명":        {"type": "string"},
                            "이_문제에서_활용": {"type": "string"},
                            "변수_설명": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "변수": {"type": "string"},
                                        "단위": {"type": "string"},
                                        "설명": {"type": "string"}
                                    },
                                    "required": ["변수","단위","설명"],
                                    "additionalProperties": False
                                }
                            },
                            "관련_개념": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["공식명","수식","개념_설명","이_문제에서_활용","변수_설명","관련_개념"],
                        "additionalProperties": False
                    }
                },
                "풀이_순서": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["문제_요약","단원","필요한_공식","풀이_순서"],
            "additionalProperties": False
        }
    }
}

def get_response_format(mode: str, depth: int):
    return RF_HINT if (mode == "analyze" and depth == 1) else RF_FULL


# ─── 시스템 프롬프트 (깊이·모드별) ───────────────────────────
def get_system_prompt(mode: str, depth: int) -> str:
    base = (
        "당신은 기계공학 전문 AI 튜터입니다. "
        "단원은 유체역학/열역학/재료역학/동역학/기계설계/진동학/제어공학/기타 중 하나로 분류하세요. "
        "단위가 혼재하면 convert_unit 함수를 호출하세요."
    )
    if mode == "feedback":
        return base + (
            " 학생의 풀이를 검토해 어디서 어떻게 틀렸는지 정확히 짚어주세요. "
            "정답을 직접 주지 말고 올바른 공식과 접근 방향을 안내하세요. "
            "문제_요약 필드에 오류 분석 결과를 작성하세요."
        )
    depth_map = {
        1: (
            "어떤 공식이 필요한지 이름과 수식만 알려주세요. "
            "개념 설명, 풀이 방법, 계산 과정은 절대 포함하지 마세요. "
            "풀이_순서도 공식 이름만 나열하세요. 학생이 스스로 풀어볼 수 있도록 최소한만 제공하세요."
        ),
        2: (
            "어떤 공식을 왜 써야 하는지 개념 중심으로 설명하세요. "
            "각 변수의 의미와 단위를 설명하고, 이 문제에서 어떻게 적용되는지 알려주세요. "
            "직접 계산해서 숫자 답을 주지는 마세요."
        ),
        3: (
            "공식과 함께 단계별 풀이 과정을 수치까지 포함해 상세히 설명하세요. "
            "각 단계에서 어떤 값을 어떻게 대입하고 계산하는지 구체적으로 안내하세요. "
            "최종 답도 포함하세요."
        ),
    }
    return base + " " + depth_map.get(depth, depth_map[2])


# ─── 라우트 ──────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data          = request.get_json() or {}
    problem       = data.get("problem", "").strip()
    image         = data.get("image")
    mime          = data.get("mime", "image/jpeg")
    depth         = int(data.get("depth", 2))
    mode          = data.get("mode", "analyze")
    user_solution = data.get("user_solution", "").strip()

    if not problem and not image:
        return jsonify({"error": "문제를 입력하거나 이미지를 업로드해주세요"}), 400

    system_msg = get_system_prompt(mode, depth)

    if mode == "feedback":
        user_content = f"[원래 문제]\n{problem}\n\n[내 풀이]\n{user_solution}"
    elif image:
        user_content = [
            {"type": "text",      "text": "이 기계공학 문제를 분석해 필요한 공식을 알려주세요."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image}"}}
        ]
    else:
        user_content = f"다음 기계공학 문제를 분석해주세요:\n\n{problem}"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": user_content}
    ]
    unit_conversions = []

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=messages, tools=TOOLS, tool_choice="auto"
        )

        while response.choices[0].finish_reason == "tool_calls":
            tool_calls = response.choices[0].message.tool_calls
            messages.append(response.choices[0].message)
            for tc in tool_calls:
                args      = json.loads(tc.function.arguments)
                converted = convert_unit(args["value"], args["from_unit"], args["to_unit"])
                unit_conversions.append({
                    "원래값": f"{args['value']} {args['from_unit']}",
                    "변환값": f"{converted} {args['to_unit']}"
                })
                messages.append({"role":"tool","tool_call_id":tc.id,"content":str(converted)})
            response = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=messages, tools=TOOLS, tool_choice="auto"
            )

        messages.append(response.choices[0].message)
        messages.append({"role": "user", "content": "위 분석을 JSON 형식으로 정리해주세요."})

        structured = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=messages,
            response_format=get_response_format(mode, depth)
        )

        result = json.loads(structured.choices[0].message.content)
        result["단위_변환"] = unit_conversions
        result["mode"]     = mode
        return jsonify(result)

    except Exception as e:
        err = str(e)
        if "image" in err.lower():
            return jsonify({"error": "이미지를 인식할 수 없습니다. 더 선명한 이미지를 올려주세요."}), 400
        return jsonify({"error": f"분석 중 오류: {err[:120]}"}), 500


if __name__ == "__main__":
    print("FormulaLens v2.0 서버 시작: http://localhost:5003")
    app.run(debug=False, port=8080)
